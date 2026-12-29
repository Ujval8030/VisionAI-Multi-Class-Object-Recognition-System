# VisionAI-Multi-Class-Object-Recognition-System
VisionAI is a Deep Learning-based Multi-Class Object Recognition System developed using Python, PyTorch, and Streamlit.

The project uses a Convolutional Neural Network (CNN) architecture based on ResNet-18 and Transfer Learning to classify images into multiple object categories.

The system uses the CIFAR-10 dataset, which contains 10 different object classes. Users can upload an image through the web interface, and the trained model predicts the object category along with its confidence score.

## Features

- Multi-class image classification
- CNN-based deep learning model
- ResNet-18 architecture
- Transfer learning using pretrained weights
- Image preprocessing and normalization
- Data augmentation
- Model training and validation
- Prediction confidence score
- Top 3 prediction results
- Interactive Streamlit interface

## Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- NumPy
- Pillow
- Deep Learning
- Computer Vision
- CNN
- ResNet-18
- Transfer Learning

## Dataset

This project uses the CIFAR-10 dataset.

CIFAR-10 contains 60,000 colour images of size 32 × 32 pixels, divided into 10 classes.

The 10 classes are:

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

The training script downloads the dataset automatically.

For this project, 5,000 images are used for training and 1,000 separate images from the training dataset are used for validation.

## Project Structure

```text
VisionAI-Multi-Class-Object-Recognition/
│
├── app.py
├── train.py
├── requirements.txt
├── metrics.json
├── README.md
└── .gitignore
```

## Installation and Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/YOUR-USERNAME/VisionAI-Multi-Class-Object-Recognition.git
```

### Step 2: Open Project Folder

```bash
cd VisionAI-Multi-Class-Object-Recognition
```

### Step 3: Create Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Train the Model

```bash
python train.py
```

This downloads the CIFAR-10 dataset, trains the model, and generates:

- model.pth
- metrics.json

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Working Methodology

The project follows these steps:

1. Dataset Collection
2. Image Preprocessing
3. Data Augmentation
4. Model Loading
5. Transfer Learning
6. Model Training
7. Model Validation
8. Image Prediction
9. Result Display

## Model Architecture

The project uses ResNet-18, a Convolutional Neural Network architecture.

ResNet-18 contains residual blocks and skip connections that help information and gradients flow through the network.

The final fully connected layer is replaced with a new classification layer containing 10 output neurons.

## Important Deep Learning Concepts

### 1. Image Classification

Image classification is a computer vision task in which a model analyses an image and assigns it to a particular category.

### 2. Multi-Class Classification

Multi-class classification means predicting one category from more than two available classes.

In this project, the model predicts one of 10 CIFAR-10 categories.

### 3. Convolutional Neural Network (CNN)

CNN is a deep learning architecture mainly used for image processing.

It automatically learns visual features such as edges, textures, shapes, and object patterns.

### 4. ResNet-18

ResNet-18 is a CNN architecture that uses residual connections.

These connections help reduce the vanishing gradient problem and make deep neural networks easier to train.

### 5. Transfer Learning

Transfer learning is a technique in which a pretrained model is reused for a new task.

This project uses ImageNet-pretrained ResNet-18 weights and replaces the final classification layer with a 10-class output layer.

### 6. Image Preprocessing

Image preprocessing prepares images before passing them to the model.

This project uses resizing, tensor conversion, and normalization.

### 7. Data Augmentation

Data augmentation creates modified versions of training images.

This project uses random horizontal flipping and random rotation to improve model generalization.

### 8. Epoch

An epoch represents one complete pass of the training dataset through the model.

This project uses 5 training epochs.

### 9. Batch Size

Batch size represents the number of images processed together during one training iteration.

The batch size used in this project is 32.

### 10. Cross-Entropy Loss

Cross-Entropy Loss is used to measure the difference between predicted class scores and actual labels.

The model tries to minimize this loss during training.

### 11. AdamW Optimizer

AdamW is an optimization algorithm used to update model parameters during training.

It uses adaptive learning rates and decoupled weight decay.

### 12. Validation Accuracy

Validation accuracy measures the percentage of correctly classified images from the validation dataset.

Formula:

Validation Accuracy =
(Correct Predictions / Total Validation Images) × 100

The actual validation accuracy is generated after training and stored in metrics.json.

### 13. Inference

Inference means using a trained model to make predictions on new images.

In this project, users upload an image and the system predicts its category.

## Training Configuration

| Parameter | Value |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Learning Method | Transfer Learning |
| Training Images | 5,000 |
| Validation Images | 1,000 |
| Epochs | 5 |
| Batch Size | 32 |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Loss Function | Cross-Entropy |

## Results

The model is evaluated using validation accuracy and loss.

The training script saves:

- Training Loss
- Training Accuracy
- Validation Loss
- Validation Accuracy
- Best Model Checkpoint

The actual performance values are stored in metrics.json after training.

Note: Accuracy depends on the training run and should be reported using the measured metrics.

## Limitations

- The model supports only 10 CIFAR-10 categories.
- It predicts one main class per image.
- It does not generate bounding boxes around objects.
- Images from unknown categories may be classified into one of the available classes.
- The current implementation uses a small training subset.

## Future Enhancements

- Train the model on the complete CIFAR-10 dataset.
- Fine-tune additional ResNet-18 layers.
- Add confusion matrix and classification reports.
- Implement precision, recall, and F1-score.
- Add Grad-CAM for visual explanations.
- Deploy the application online using Streamlit Community Cloud.

## Conclusion

VisionAI demonstrates how deep learning and transfer learning can be applied to image classification tasks.

By combining PyTorch, ResNet-18, and Streamlit, the project provides an interactive system that can classify images into multiple object categories.

The project also demonstrates practical concepts of CNNs, image preprocessing, model training, validation, and inference.

