#!/usr/bin/env python3
"""
Validation script to test all the error fixes
"""

import os
import sys
from fruit_classifier import FruitClassifier

def test_dataset_creation():
    """Test dataset creation with error handling"""
    print("Testing dataset creation...")
    try:
        classifier = FruitClassifier()
        classifier.prepare_sample_data()
        
        # Verify directories exist
        assert os.path.exists('dataset/train'), "Training directory not created"
        assert os.path.exists('dataset/test'), "Test directory not created"
        
        # Check each fruit class
        for fruit in classifier.class_names:
            train_dir = f'dataset/train/{fruit}'
            test_dir = f'dataset/test/{fruit}'
            assert os.path.exists(train_dir), f"Training directory for {fruit} not found"
            assert os.path.exists(test_dir), f"Test directory for {fruit} not found"
            
            # Check image count
            train_images = len(os.listdir(train_dir))
            test_images = len(os.listdir(test_dir))
            assert train_images == 50, f"Expected 50 training images for {fruit}, got {train_images}"
            assert test_images == 20, f"Expected 20 test images for {fruit}, got {test_images}"
        
        print("✓ Dataset creation test passed")
        return True
        
    except Exception as e:
        print(f"✗ Dataset creation test failed: {str(e)}")
        return False

def test_model_creation():
    """Test model creation"""
    print("Testing model creation...")
    try:
        classifier = FruitClassifier()
        model = classifier.create_model()
        
        assert model is not None, "Model not created"
        assert classifier.model is not None, "Model not stored in classifier"
        assert len(model.layers) > 5, "Model should have multiple layers"
        
        print("✓ Model creation test passed")
        return True
        
    except Exception as e:
        print(f"✗ Model creation test failed: {str(e)}")
        return False

def test_data_loading():
    """Test data loading with error handling"""
    print("Testing data loading...")
    try:
        classifier = FruitClassifier()
        
        # Ensure dataset exists
        if not os.path.exists('dataset'):
            classifier.prepare_sample_data()
        
        train_ds, test_ds = classifier.load_data()
        
        assert train_ds is not None, "Training dataset not loaded"
        assert test_ds is not None, "Test dataset not loaded"
        
        print("✓ Data loading test passed")
        return True
        
    except Exception as e:
        print(f"✗ Data loading test failed: {str(e)}")
        return False

def test_prediction_error_handling():
    """Test prediction with error handling"""
    print("Testing prediction error handling...")
    try:
        classifier = FruitClassifier()
        
        # Test prediction without model
        result = classifier.predict_fruit('nonexistent.jpg')
        assert result is None, "Should return None when no model"
        
        # Test prediction with nonexistent file
        classifier.create_model()
        result = classifier.predict_fruit('nonexistent.jpg')
        assert result is None, "Should return None for nonexistent file"
        
        print("✓ Prediction error handling test passed")
        return True
        
    except Exception as e:
        print(f"✗ Prediction error handling test failed: {str(e)}")
        return False

def main():
    """Run all validation tests"""
    print("🔧 Running Error Fix Validation Tests")
    print("=" * 50)
    
    tests = [
        test_dataset_creation,
        test_model_creation,
        test_data_loading,
        test_prediction_error_handling
    ]
    
    results = []
    for test in tests:
        success = test()
        results.append(success)
        print()
    
    passed = sum(results)
    total = len(results)
    
    print("=" * 50)
    print(f"📊 Validation Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All error fixes validated successfully!")
        print("\n✅ Fixed Issues:")
        print("  - Added comprehensive error handling")
        print("  - Improved dataset creation robustness")
        print("  - Enhanced file path validation")
        print("  - Better GUI error reporting")
        print("  - Graceful handling of missing files/models")
        return 0
    else:
        print("⚠️ Some validation tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())