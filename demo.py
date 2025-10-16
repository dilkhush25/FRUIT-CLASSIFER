#!/usr/bin/env python3
"""
Demo script for the Fruit Classifier CNN model
"""

from fruit_classifier import FruitClassifier
import os

def main():
    print("🍎 Fruit Classifier Demo")
    print("=" * 40)
    
    # Initialize classifier
    classifier = FruitClassifier()
    
    print("1. Creating CNN model...")
    model = classifier.create_model()
    print(f"   Model created with {model.count_params():,} parameters")
    
    print("\n2. Preparing sample dataset...")
    classifier.prepare_sample_data()
    print("   ✓ Dataset created with synthetic fruit images")
    
    print("\n3. Training the model...")
    history = classifier.train_model(epochs=5)  # Quick training for demo
    
    print("\n4. Evaluating model performance...")
    accuracy, loss = classifier.evaluate_model()
    print(f"   Final accuracy: {accuracy:.4f}")
    
    print("\n5. Saving trained model...")
    classifier.save_model()
    
    print("\n6. Testing prediction on sample images...")
    # Test on some sample images from the dataset
    test_images = []
    for fruit in classifier.class_names:
        fruit_dir = f'dataset/test/{fruit}'
        if os.path.exists(fruit_dir):
            images = os.listdir(fruit_dir)
            if images:
                test_images.append(os.path.join(fruit_dir, images[0]))
    
    for img_path in test_images[:3]:  # Test first 3 images
        fruit_name, confidence = classifier.predict_fruit(img_path)
        actual_fruit = os.path.basename(os.path.dirname(img_path))
        print(f"   Image: {os.path.basename(img_path)}")
        print(f"   Predicted: {fruit_name} ({confidence:.2%})")
        print(f"   Actual: {actual_fruit}")
        print(f"   {'✓ Correct' if fruit_name == actual_fruit else '✗ Incorrect'}")
        print()
    
    print("Demo completed! 🎉")
    print("\nNext steps:")
    print("- Run 'python fruit_classifier_gui.py' for the GUI interface")
    print("- Add real fruit images to improve accuracy")
    print("- Experiment with different model architectures")

if __name__ == "__main__":
    main()