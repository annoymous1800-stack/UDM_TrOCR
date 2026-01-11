import os
import sys
import random
import shutil
import warnings

# --- 1. CRITICAL FIX: Force CPU to avoid "libnvrtc.so" Core Dump ---
# We hide the GPU from TensorFlow because the specific CUDA libraries 
# required for the U-Net prediction are missing or mismatched in your environment.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Disable TF logging and optimizations
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import patoolib
import tensorflow as tf
from tqdm import tqdm

print("TensorFlow configured to use CPU (Bypassing GPU driver errors).")

# --- 2. Constants & Paths ---
RAR_FILE = 'data_unet_grey_interline_noise.rar'
OUTPUT_FOLDER = 'U-net_data/'
IMG_WIDTH = 256
IMG_HEIGHT = 256
IMG_CHANNELS = 1

TEST_IMG_PATH = os.path.join(OUTPUT_FOLDER, 'test/images_test/')
TEST_MASK_PATH = os.path.join(OUTPUT_FOLDER, 'test/masks_test/')

# --- 3. Helper Functions ---

def setup_data():
    """Extracts data if it doesn't exist."""
    check_file = os.path.join(OUTPUT_FOLDER, 'train/images_train/0.png')
    if not os.path.exists(OUTPUT_FOLDER) or not os.path.exists(check_file):
        print(f"Extracting {RAR_FILE}...")
        try:
            patoolib.extract_archive(RAR_FILE, outdir=OUTPUT_FOLDER)
        except Exception as e:
            print(f"Error extracting archive: {e}")
            sys.exit(1)
    else:
        print("Data extraction already performed.")

def load_image(path):
    """Loads image, resizes, and ensures correct shape."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    return img

def load_mask(path):
    """Loads mask, resizes, thresholds, and ensures correct shape."""
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None: return None
    mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT))
    # Binarize the mask
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask

def load_test_dataset(test_ids):
    """Loads all test images into memory with correct 4D shape."""
    # Initialize with 4 dimensions: (Batch, H, W, Channels)
    X = np.zeros((len(test_ids), IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), dtype=np.uint8)
    Y = np.zeros((len(test_ids), IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.uint8)

    print('Loading test data...')
    sys.stdout.flush()

    valid_count = 0
    for n, id_ in tqdm(enumerate(test_ids), total=len(test_ids)):
        # Load Image
        img_path = os.path.join(TEST_IMG_PATH, id_)
        img = load_image(img_path)
        
        # Load Mask
        mask_path = os.path.join(TEST_MASK_PATH, id_)
        mask = load_mask(mask_path)

        if img is not None and mask is not None:
            # Add channel dimension: (256, 256) -> (256, 256, 1)
            X[n] = np.expand_dims(img, axis=-1)
            Y[n] = np.expand_dims(mask, axis=-1)
            valid_count += 1

    print(f'Loaded {valid_count} valid image/mask pairs.')
    return X, Y

# --- 4. Main Execution ---

def main():
    # A. Setup
    setup_data()

    # B. Get File IDs
    try:
        test_ids = next(os.walk(TEST_IMG_PATH))[2]
    except StopIteration:
        print(f"Error: No files found in {TEST_IMG_PATH}")
        return

    print(f"Number of test images found: {len(test_ids)}")

    # C. Load Data
    X_test, Y_test = load_test_dataset(test_ids)

    # D. Load Model
    print("Loading model...")
    try:
        model = tf.keras.models.load_model('my_models_savedmodel')
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # E. Predict
    print("Running predictions (CPU)...")
    # Batch size slightly larger for CPU
    preds_test = model.predict(X_test, batch_size=32, verbose=1)
    
    # Threshold predictions
    preds_test_t = (preds_test > 0.5).astype(np.uint8)

    # F. Visualization
    print("Generating results image...")
    
    num_samples = 7
    if len(X_test) < num_samples:
        num_samples = len(X_test)
        
    random_indices = random.sample(range(len(X_test)), num_samples)

    # Create figure
    fig, axes = plt.subplots(nrows=num_samples, ncols=3, figsize=(10, 3 * num_samples))
    
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, ix in enumerate(random_indices):
        # 1. Input Image
        axes[i, 0].imshow(X_test[ix].squeeze(), cmap='gray')
        axes[i, 0].set_title(f"Input {ix}")
        axes[i, 0].axis('off')

        # 2. Ground Truth
        axes[i, 1].imshow(Y_test[ix].squeeze(), cmap='gray')
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis('off')

        # 3. Prediction (Scale 0-1 to 0-255 if needed for visibility)
        pred_img = preds_test_t[ix].squeeze()
        if pred_img.max() <= 1:
            pred_img = pred_img * 255

        axes[i, 2].imshow(pred_img, cmap='gray')
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis('off')

    plt.tight_layout()
    save_filename = 'unet_predictions.png'
    plt.savefig(save_filename)
    print(f"Visualization saved to: {save_filename}")
    plt.close()

if __name__ == "__main__":
    main()