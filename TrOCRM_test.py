import os
import sys
import random
import shutil
import warnings

# --- 1. Environment Configuration (Crucial for TF/PyTorch Coexistence) ---
# Disable oneDNN optimizations to reduce noise/errors
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# Suppress heavy TF logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

import torch
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import patoolib
from torch.utils.data import Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# Attempt to fix TensorFlow GPU Memory Growth (Prevents "Core Dumped" when mixing frameworks)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("TensorFlow GPU memory growth enabled.")
    except RuntimeError as e:
        print(f"TensorFlow GPU setup error: {e}")

# If the error persists, uncomment the line below to force TF to use CPU (often fixes libnvrtc issues)
# tf.config.set_visible_devices([], 'GPU')

# --- 2. Constants & Paths ---
RAR_CLEAR = 'TrOCRM_clear_data.rar'
DIR_CLEAR = 'TrOCRM_clear_data'
RAR_NOISE = 'TrOCRM_noise_data.rar'
DIR_NOISE = 'TrOCRM_noise_data'

# Check if CUDA is available for PyTorch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch using device: {DEVICE}")

# --- 3. Helper Functions ---

def extract_data_if_needed():
    """Extracts RAR archives if directories don't exist."""
    if not os.path.exists(DIR_CLEAR) or not os.path.exists(os.path.join(DIR_CLEAR, 'train/caption.txt')):
        print(f"Extracting {RAR_CLEAR}...")
        patoolib.extract_archive(RAR_CLEAR, outdir=DIR_CLEAR)
    
    if not os.path.exists(DIR_NOISE) or not os.path.exists(os.path.join(DIR_NOISE, 'images_test/caption.txt')):
        print(f"Extracting {RAR_NOISE}...")
        patoolib.extract_archive(RAR_NOISE, outdir=DIR_NOISE)
    
    print("Data extraction complete or already exists.")

def load_captions(filepath):
    """Loads and preprocesses caption files."""
    try:
        df = pd.read_csv(filepath, sep='\t', header=None, names=["file_name", "text"], quoting=3)
        df['file_name'] = df['file_name'].astype(str).apply(lambda x: x + '.jpg')
        df.dropna(inplace=True)
        return df
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        sys.exit(1)

def resize_and_pad(img, size, pad_color=255):
    """Resizes image while maintaining aspect ratio and padding the rest."""
    h, w = img.shape[:2]
    sh, sw = size

    # Interpolation method
    interp = cv2.INTER_AREA if h > sh or w > sw else cv2.INTER_CUBIC

    # Aspect ratios
    aspect = float(w) / h
    s_aspect = float(sw) / sh

    if (s_aspect > aspect) or ((s_aspect == 1) and (aspect <= 1)):  # New horizontal image
        new_h = sh
        new_w = np.round(new_h * aspect).astype(int)
        pad_horz = float(sw - new_w) / 2
        pad_left, pad_right = np.floor(pad_horz).astype(int), np.ceil(pad_horz).astype(int)
        pad_top, pad_bot = 0, 0
    else:  # New vertical image
        new_w = sw
        new_h = np.round(float(new_w) / aspect).astype(int)
        pad_vert = float(sh - new_h) / 2
        pad_top, pad_bot = np.floor(pad_vert).astype(int), np.ceil(pad_vert).astype(int)
        pad_left, pad_right = 0, 0

    # Handle color
    if len(img.shape) == 3 and not isinstance(pad_color, (list, tuple, np.ndarray)):
        pad_color = [pad_color] * 3

    # Scale and pad
    scaled_img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    scaled_img = cv2.copyMakeBorder(
        scaled_img, pad_top, pad_bot, pad_left, pad_right, 
        borderType=cv2.BORDER_CONSTANT, value=pad_color
    )
    return scaled_img

# --- 4. Dataset Class ---

class IAMDataset(Dataset):
    def __init__(self, root_dir, df, processor, max_target_length=490):
        self.root_dir = root_dir
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        file_name = self.df['file_name'][idx]
        text = self.df['text'][idx]
        img_path = os.path.join(self.root_dir, file_name)

        image = cv2.imread(img_path)
        if image is None:
            # Handle missing images gracefully
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Processor handles resizing internally, but manual resize helps consistency
        pixel_values = self.processor(image, return_tensors="pt").pixel_values

        labels = self.processor.tokenizer(
            text, padding="max_length", max_length=self.max_target_length
        ).input_ids
        
        # -100 tells PyTorch to ignore these tokens in loss calculation
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]

        return {"pixel_values": pixel_values.squeeze(), "labels": torch.tensor(labels)}

# --- 5. Main Execution ---

def main():
    # A. Setup
    extract_data_if_needed()

    # B. Load DataFrames
    train_df = load_captions(os.path.join(DIR_CLEAR, 'train/caption.txt'))
    test_df = load_captions(os.path.join(DIR_CLEAR, '2014/caption.txt'))
    test_df_noise = load_captions(os.path.join(DIR_NOISE, 'images_test/caption.txt'))

    # Shuffle
    train_df = train_df.sample(frac=1).reset_index(drop=True)

    # C. Initialize Processor & Model
    print("Loading TrOCR model...")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    
    # Load your fine-tuned model
    try:
        model_TrOCR = VisionEncoderDecoderModel.from_pretrained("TrOCRM_models/checkpoint-6500")
    except Exception:
        print("Could not find local checkpoint. Loading base model for demo purposes.")
        model_TrOCR = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

    model_TrOCR.to(DEVICE)
    model_TrOCR.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model_TrOCR.config.pad_token_id = processor.tokenizer.pad_token_id
    model_TrOCR.config.vocab_size = model_TrOCR.config.decoder.vocab_size

    # D. Load UDM (TensorFlow)
    print("Loading UDM model...")
    try:
        UDM = tf.keras.models.load_model('my_models_savedmodel')
    except Exception as e:
        print(f"Error loading UDM model: {e}")
        return

    # E. Create Datasets
    eval_dataset = IAMDataset(root_dir=os.path.join(DIR_CLEAR, '2014/'), df=test_df, processor=processor)
    eval_dataset_noise = IAMDataset(root_dir=os.path.join(DIR_NOISE, 'images_test/'), df=test_df_noise, processor=processor)

    print(f"Training examples: {len(train_df)}")
    print(f"Validation examples: {len(test_df)}")

    # F. Inference Function
    def ocr_image(src_img):
        # Move inputs to same device as model
        pixel_values = processor(images=src_img, return_tensors="pt").pixel_values.to(DEVICE)
        with torch.no_grad():
            generated_ids = model_TrOCR.generate(pixel_values)
        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # G. Visualization Logic
    random_indices = random.sample(range(len(eval_dataset)), min(5, len(eval_dataset)))

    def save_plot(filename, dataset, dataframe, title, use_udm=False):
        cols = 3 if use_udm else 2
        fig, axes = plt.subplots(nrows=len(random_indices), ncols=cols, figsize=(17, 5 * len(random_indices)))
        
        # Handle case where there is only 1 row (axes is 1D array)
        if len(random_indices) == 1:
            axes = np.expand_dims(axes, axis=0)

        for i, ix in enumerate(random_indices):
            image_path = os.path.join(dataset.root_dir, dataframe['file_name'][ix])
            image = cv2.imread(image_path)
            if image is None: continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 1. Input Image
            axes[i, 0].imshow(image)
            axes[i, 0].set_title('Input Image')
            axes[i, 0].axis('off')

            final_input_for_ocr = image

            # 2. UDM Processing (Optional)
            if use_udm:
                resized_image = resize_and_pad(image, (256, 256), 255)
                image_gray = cv2.cvtColor(resized_image, cv2.COLOR_RGB2GRAY)
                _, image_black = cv2.threshold(image_gray, 70, 255, cv2.THRESH_BINARY)
                
                # Prepare for TF
                image_array = np.zeros((1, 256, 256), dtype=np.uint8) # Batch size 1
                image_array[0] = image_black
                
                # TF Prediction
                pred = UDM.predict(image_array, verbose=0)
                pred_th = (pred > 0.5).astype(np.uint8)
                
                # Visualization
                axes[i, 1].imshow(pred_th[0], cmap='gray')
                axes[i, 1].set_title('UDM Cleaned')
                axes[i, 1].axis('off')

                # Prepare for TrOCR
                final_input_for_ocr = cv2.cvtColor(pred_th[0] * 255, cv2.COLOR_GRAY2RGB)

            # 3. Model Output
            col_idx = 2 if use_udm else 1
            text_out = ocr_image(final_input_for_ocr)
            
            axes[i, col_idx].text(0.5, 0.5, text_out, ha='center', va='center', fontsize=16, wrap=True)
            axes[i, col_idx].axis('off')
            axes[i, col_idx].set_title('Prediction')

        fig.suptitle(title, fontsize=20)
        plt.tight_layout()
        plt.savefig(filename)
        print(f"Saved result to {filename}")
        plt.close(fig)

    # Generate Plots
    print("Generating Clean Data results...")
    save_plot('result_clean.png', eval_dataset, test_df, 'Clean Data Predictions')

    print("Generating Noisy Data results...")
    save_plot('result_noisy.png', eval_dataset_noise, test_df_noise, 'Noisy Data Predictions')

    print("Generating Denoised results...")
    save_plot('result_denoised.png', eval_dataset_noise, test_df_noise, 'UDM + TrOCR Predictions', use_udm=True)
    
    print("Done.")

if __name__ == "__main__":
    main()