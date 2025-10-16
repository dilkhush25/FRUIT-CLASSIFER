import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from PIL import Image
import requests
from io import BytesIO

class FruitClassifier:
    def __init__(self, img_size=(128, 128), num_classes=5):
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        self.class_names = ['apple', 'banana', 'orange', 'grape', 'strawberry']
        
    def create_model(self):
        """Create a CNN model for fruit classification"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(*self.img_size, 3)),
            
            # Data augmentation
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            
            # Rescaling
            layers.Rescaling(1./255),
            
            # First convolutional block
            layers.Conv2D(32, 3, activation='relu'),
            layers.MaxPooling2D(),
            
            # Second convolutional block
            layers.Conv2D(64, 3, activation='relu'),
            layers.MaxPooling2D(),
            
            # Third convolutional block
            layers.Conv2D(128, 3, activation='relu'),
            layers.MaxPooling2D(),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def prepare_sample_data(self):
        """Create sample fruit images for demonstration"""
        try:
            print("Creating sample dataset...")
            
            # Create directories
            os.makedirs('dataset/train', exist_ok=True)
            os.makedirs('dataset/test', exist_ok=True)
            
            # Generate synthetic fruit data (colored circles representing fruits)
            np.random.seed(42)
            
            for split in ['train', 'test']:
                samples_per_class = 50 if split == 'train' else 20
                
                for i, fruit in enumerate(self.class_names):
                    fruit_dir = f'dataset/{split}/{fruit}'
                    os.makedirs(fruit_dir, exist_ok=True)
                    
                    for j in range(samples_per_class):
                        try:
                            # Create synthetic fruit image
                            img = self.create_synthetic_fruit(fruit, i)
                            img_path = f'{fruit_dir}/{fruit}_{j}.png'
                            img.save(img_path)
                        except Exception as e:
                            print(f"Error creating image {img_path}: {str(e)}")
                            continue
            
            print("Sample dataset created!")
            
        except Exception as e:
            print(f"Error creating dataset: {str(e)}")
            raise
    
    def create_synthetic_fruit(self, fruit_name, class_idx):
        """Create synthetic fruit images with different colors and patterns"""
        img = Image.new('RGB', self.img_size, color='white')
        pixels = np.array(img)
        
        # Define fruit colors
        colors = {
            'apple': (255, 0, 0),      # Red
            'banana': (255, 255, 0),   # Yellow
            'orange': (255, 165, 0),   # Orange
            'grape': (128, 0, 128),    # Purple
            'strawberry': (255, 20, 147) # Deep pink
        }
        
        # Create circular fruit shape with some noise
        center_x, center_y = self.img_size[0] // 2, self.img_size[1] // 2
        radius = min(self.img_size) // 3
        
        for x in range(self.img_size[0]):
            for y in range(self.img_size[1]):
                distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                if distance < radius + np.random.normal(0, 5):
                    # Add some color variation
                    base_color = colors[fruit_name]
                    noise = np.random.randint(-30, 30, 3)
                    final_color = tuple(np.clip(np.array(base_color) + noise, 0, 255))
                    pixels[y, x] = final_color
        
        return Image.fromarray(pixels.astype('uint8'))
    
    def load_data(self):
        """Load and preprocess the dataset"""
        try:
            # Check if dataset directories exist
            if not os.path.exists('dataset/train'):
                raise FileNotFoundError("Training dataset directory not found. Please create dataset first.")
            if not os.path.exists('dataset/test'):
                raise FileNotFoundError("Test dataset directory not found. Please create dataset first.")
            
            train_ds = keras.utils.image_dataset_from_directory(
                'dataset/train',
                image_size=self.img_size,
                batch_size=32,
                label_mode='categorical',
                validation_split=None,
                seed=42
            )
            
            test_ds = keras.utils.image_dataset_from_directory(
                'dataset/test',
                image_size=self.img_size,
                batch_size=32,
                label_mode='categorical',
                validation_split=None,
                seed=42
            )
            
            return train_ds, test_ds
            
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            raise
    
    def train_model(self, epochs=20):
        """Train the CNN model"""
        if not os.path.exists('dataset'):
            self.prepare_sample_data()
        
        train_ds, test_ds = self.load_data()
        
        # Create model if not exists
        if self.model is None:
            self.create_model()
        
        print("Training model...")
        history = self.model.fit(
            train_ds,
            validation_data=test_ds,
            epochs=epochs,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        if not os.path.exists('dataset'):
            print("No dataset found. Creating sample data first...")
            self.prepare_sample_data()
        
        _, test_ds = self.load_data()
        
        if self.model is None:
            print("No trained model found!")
            return
        
        test_loss, test_accuracy = self.model.evaluate(test_ds, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        return test_accuracy, test_loss
    
    def predict_fruit(self, image_path):
        """Predict fruit type from image"""
        try:
            if self.model is None:
                print("Model not trained yet!")
                return None
            
            # Check if image file exists
            if not os.path.exists(image_path):
                print(f"Image file not found: {image_path}")
                return None
            
            # Load and preprocess image
            img = keras.utils.load_img(image_path, target_size=self.img_size)
            img_array = keras.utils.img_to_array(img)
            img_array = tf.expand_dims(img_array, 0)  # Create batch dimension
            
            # Make prediction
            predictions = self.model.predict(img_array, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            
            return self.class_names[predicted_class], confidence
            
        except Exception as e:
            print(f"Error during prediction: {str(e)}")
            return None
    
    def save_model(self, filepath='fruit_classifier_model.h5'):
        """Save the trained model"""
        if self.model is not None:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='fruit_classifier_model.h5'):
        """Load a pre-trained model"""
        if os.path.exists(filepath):
            self.model = keras.models.load_model(filepath)
            print(f"Model loaded from {filepath}")
        else:
            print(f"Model file {filepath} not found!")

def main():
    # Create classifier instance
    classifier = FruitClassifier()
    
    # Create and display model architecture
    model = classifier.create_model()
    print("Model Architecture:")
    model.summary()
    
    # Train the model
    print("\nStarting training...")
    history = classifier.train_model(epochs=15)
    
    # Evaluate the model
    print("\nEvaluating model...")
    classifier.evaluate_model()
    
    # Save the model
    classifier.save_model()
    
    print("\nFruit classifier training completed!")

if __name__ == "__main__":
    main()