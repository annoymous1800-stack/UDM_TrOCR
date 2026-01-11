# Inclusive mathematics education based on digital learning
Project Reference : 2021-1-FR01-KA220-HED-000023486.

This work is part of the IMEDiL (Inclusive Mathematics Education based on Digital Learning) program that seeks to create digital tools to help and assist the impaired persuing STEM education.

![](images_read_me/Nome.jpg)
![](images_read_me/Logo_Erasmus_2023.png)

# U-net De-noising model for Transformer Optical Recognition for Mathematical equations.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)


Brief description of your project.

## Table of Contents

- [Features](#features)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [License](#license)


## Features

- Creation and training from scratch of a U-net model for de-noising and removing grids from the images of student's 
textbooks and only keeping the necessary data to be fed to the OCR.
- the use of transfer learning and retraining on TrOCR on handwritten mathematical equations with latex outputs to create
a model to help solve the problem.


## Getting Started

### Prerequisites

Python 3.9.

An Nvidia GPU will be needed.

### Installation

- Glone this project:

```git clone repo_id```

- Install the dependencies and prepare the environment

```pip install -r requirements.txt```


- Datasets:

  - UDM training and  testing data: https://drive.google.com/file/d/1wjLqcp8TkWXxtWV_f2FAMVRYqbdkB-qk/view?usp=sharing
  - TrOCR clear training and testing data: https://drive.google.com/file/d/1qBkl3bYw9UVpfreW3_ovN4GJ9AoI9PXh/view?usp=sharing
  - TrOCR noise testing data: https://drive.google.com/file/d/1gmweODF540CEQ_e9W3kSJGJeUHPhJ7AS/view?usp=sharing


- Pre-trained models:

  - UDM model https://drive.google.com/file/d/1_UaP1W6heDkWEBOOCCASN5P362oNZF3q/view?usp=sharing
  - TrOCRM model: https://drive.google.com/file/d/1Nf7XHnTnMnFvVyZBbJtvPz1ZlyNRiY3o/view?usp=sharing



- Put ```TrOCRM_clear_data.rar``` ```TrOCRM_noise_data.rar``` and ```data_unet_grey_interline_noise.rar``` in the root
directory of the project, do not extract them, it will be done automatically when you run a script.


- Extract the U-NET model in the root directory of the project so that you have ```UDM-TrOCRM/my_models_savedmodel/*```.


- Extract the TrOCR checkpoint in a file so that you have ```UDM-TrOCRM/TrOCRM_models/checkpoint-6500/*```.


## Usage

Argparse was not used in these scripts, you can directly run the needed script without any arguments.

- You can train the models using the ```Data_preparation_and_UDM_model_training.py``` and ```TrOCRM_training.py``` scripts.

Warning: TrOCR models have a large volume, make use to have the necessary space (about 5 Go per model/checkpoint)


- You can test the models using the ```UDM_testing.py``` and ```TrOCRM_test.py``` scripts.


- You can compute the scores the TrOCRM model using the ```TrOCRM_score.py``` script.

## Results

On random images from the test sets: (not even loaded during training).
- UDM:
  - Example UDM training image:
 
  
![Example UDM training image](images_read_me/img1.png)

  - Multiple example of UDM de-noising:

![Example UDM training image](images_read_me/3.png)

![Example UDM training image](images_read_me/4.png)

![Example UDM training image](images_read_me/5.png)

- TrOCR:

  - Multiple examples of the model's predictions on random input images from the test set with no noise:

![Multiple examples of the model's predictions on random input images from the test set with no noise](images_read_me/7.png)

  - Multiple examples of the model's predictions on random input images from the test set with noise:

![Multiple examples of the model's predictions on random input images from the test set with noise](images_read_me/8.png)

  - Multiple examples of the model's predictions on random input images from the test set with noise the were de-noised
with UDM before the inference:

![Multiple examples of the model's predictions on random input images from the test set with noise the were de-noised
with UDM before the inference](images_read_me/9.png)


- Exact Match rate (Exp Rate) on noised test set: 0.4%  with a Character Error Rate (CER) of 76.6%


- Exact Match rate (Exp Rate) on clear test set: 26.3% with a Character Error Rate (CER) of 32.2%



## License

This project is licensed under the MIT License.

