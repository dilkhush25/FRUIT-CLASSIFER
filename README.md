# Python Projects Collection

This repository contains multiple Python applications including GUI interfaces and machine learning models.

## Projects

### 1. Fruit Classifier Main UI (`main.py`)
A streamlined fruit classifier interface with essential features for quick model training and image classification.

### 2. Fruit Classifier CNN (`fruit_classifier.py`)
A Convolutional Neural Network for classifying different types of fruits from images.

**Features:**
- CNN model with data augmentation
- Support for 5 fruit types: apple, banana, orange, grape, strawberry
- Synthetic dataset generation for training
- Model saving/loading capabilities
- Image preprocessing and prediction

### 3. Fruit Classifier GUI (`fruit_classifier_gui.py`)
A complete GUI interface for the fruit classifier with training and prediction capabilities.

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

### Fruit Classifier Main UI:
```bash
python main.py
```

### Fruit Classifier Demo:
```bash
python demo.py
```

### Fruit Classifier GUI:
```bash
python fruit_classifier_gui.py
```

## Requirements

- Python 3.8+
- TensorFlow 2.13+
- tkinter (included with Python)
- PIL/Pillow
- NumPy
- Matplotlib
- Scikit-learn

## Fruit Classifier Usage

1. **Create Dataset**: Generate synthetic fruit images for training
2. **Train Model**: Train the CNN on the dataset (takes a few minutes)
3. **Load Model**: Load a pre-trained model
4. **Classify Images**: Select and classify fruit images

The model uses a simple CNN architecture with data augmentation and achieves good accuracy on the synthetic dataset. For better real-world performance, replace the synthetic data with actual fruit images.