### 📚 Project Title

Sign Language Recognition using Deep Learning

### 📌 Project Overview

This project implements a Convolutional Neural Network (CNN) to classify hand gestures from the American Sign Language (ASL) alphabet. Utilizing the Sign MNIST dataset, the model translates static hand signs into their corresponding text characters. The goal of this project is to bridge the communication gap for the hearing and speech impaired by providing a real-time computer vision solution that recognizes fingerspelling.

### 🛠️ Tech Stack

Language: Python 3.x

Deep Learning: TensorFlow, Keras

Data Analysis: Pandas, NumPy

Visualization: Matplotlib, Seaborn

Image Processing: OpenCV

### 🔧Key Features

Hand detection and preprocessing

CNN-based gesture classification

Real-time webcam integration

Gesture-controlled interfaces

### 🚀 Model Architecture

The model follows a sequential architecture optimized for grayscale image classification:

Input Layer: 28×28×1 image data.

Convolutional Layer 1: 64 filters, ReLU activation.

Normalization: BatchNormalization for training stability.

Pooling: MaxPooling (2×2).

Convolutional Layer 2: 128 filters.

Dropout: 30% to prevent overfitting.

Flattening: Converts 2D feature maps to a 1D vector.

Dense Layer: 256 neurons.

Output Layer: 24 neurons with Softmax activation.

### 📚 Datasets

https://www.kaggle.com/datasets/datamunge/sign-language-mnist

Sign Language MNIST (28x28 grayscale images).

Architecture: Convolutional Neural Network (CNN) built with Keras/TensorFlow.

Classes: 24 classes (Letters A-Y, excluding J and Z due to motion requirements).

### 📁Dataset Structure

Plaintext

├── sign_mnist_train/

└── sign_mnist_train.csv  # 27,455 samples

├── sign_mnist_test/

└── sign_mnist_test.csv   # 7,172 samples

├── amer_sign2.png            # Reference images

└── sign_language_model.keras # Saved trained model


### 📈 Result

The model underwent training for 20 epochs, achieving significant convergence between training and validation metrics.

Test Accuracy: ~98% (varies slightly by run).

Loss: Significant reduction in Categorical Crossentropy loss over 20 iterations.

Inference: The model successfully distinguishes between visually similar signs (e.g., 'M' vs 'N') through the use of Dropout and Batch Normalization.

### ⚠️ Disclaimer
This project is developed for educational and research purposes only.

Not for Critical Use: This model should not be relied upon for emergency medical or legal translation.

Hardware Variation: Performance may vary significantly based on lighting conditions, background clutter, and webcam quality.

Dataset Limitation: This model recognizes static gestures only; it does not support dynamic signs requiring movement (such as the letters 'J' and 'Z').

### 💻 How to Run

Clone the repository:

Bash

git clone https://github.com/your-username/sign-language-model.git

Install dependencies:

Bash

pip install tensorflow pandas numpy matplotlib seaborn opencv-python

Train & Evaluate:

Open the Jupyter Notebook and execute the cells for data preprocessing and model fitting.

### ✍️ Author

Muhammad Abdulkareem 

Machine Learning Engineer / Developer

abdulkareemmuhammad683@gmail.com
