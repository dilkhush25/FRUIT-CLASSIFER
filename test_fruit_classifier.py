import unittest
import os
import shutil
import numpy as np
from PIL import Image
import tempfile
from unittest.mock import patch, MagicMock
from fruit_classifier import FruitClassifier

class TestFruitClassifier(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.classifier = FruitClassifier(img_size=(64, 64), num_classes=5)
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        
    def tearDown(self):
        """Clean up after each test method."""
        # Clean up test directory
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        
        # Clean up dataset directory if created
        if os.path.exists('dataset'):
            shutil.rmtree('dataset')
            
        # Clean up model files
        for file in ['fruit_classifier_model.h5']:
            if os.path.exists(file):
                os.remove(file)
    
    def test_initialization(self):
        """Test FruitClassifier initialization."""
        self.assertEqual(self.classifier.img_size, (64, 64))
        self.assertEqual(self.classifier.num_classes, 5)
        self.assertEqual(len(self.classifier.class_names), 5)
        self.assertIn('apple', self.classifier.class_names)
        self.assertIn('banana', self.classifier.class_names)
        self.assertIsNone(self.classifier.model)
    
    def test_create_model(self):
        """Test CNN model creation."""
        model = self.classifier.create_model()
        
        # Check model is created
        self.assertIsNotNone(model)
        self.assertIsNotNone(self.classifier.model)
        
        # Check model architecture
        self.assertEqual(len(model.layers) > 5, True)  # Should have multiple layers
        
        # Check input shape
        expected_input_shape = (None, 64, 64, 3)
        self.assertEqual(model.input_shape, expected_input_shape)
        
        # Check output shape
        expected_output_shape = (None, 5)
        self.assertEqual(model.output_shape, expected_output_shape)
        
        # Check model is compiled
        self.assertIsNotNone(model.optimizer)
        self.assertIsNotNone(model.loss)
    
    def test_create_synthetic_fruit(self):
        """Test synthetic fruit image generation."""
        # Test each fruit type
        for i, fruit in enumerate(self.classifier.class_names):
            img = self.classifier.create_synthetic_fruit(fruit, i)
            
            # Check image properties
            self.assertIsInstance(img, Image.Image)
            self.assertEqual(img.size, self.classifier.img_size)
            self.assertEqual(img.mode, 'RGB')
            
            # Check image is not completely white (has some color)
            img_array = np.array(img)
            self.assertFalse(np.all(img_array == 255))
    
    def test_prepare_sample_data(self):
        """Test sample dataset creation."""
        self.classifier.prepare_sample_data()
        
        # Check directories are created
        self.assertTrue(os.path.exists('dataset'))
        self.assertTrue(os.path.exists('dataset/train'))
        self.assertTrue(os.path.exists('dataset/test'))
        
        # Check each fruit class directory
        for fruit in self.classifier.class_names:
            train_dir = f'dataset/train/{fruit}'
            test_dir = f'dataset/test/{fruit}'
            
            self.assertTrue(os.path.exists(train_dir))
            self.assertTrue(os.path.exists(test_dir))
            
            # Check number of images
            train_images = os.listdir(train_dir)
            test_images = os.listdir(test_dir)
            
            self.assertEqual(len(train_images), 50)
            self.assertEqual(len(test_images), 20)
            
            # Check image files exist and are valid
            for img_file in train_images[:3]:  # Check first 3
                img_path = os.path.join(train_dir, img_file)
                self.assertTrue(os.path.exists(img_path))
                
                # Try to open image
                img = Image.open(img_path)
                self.assertEqual(img.size, self.classifier.img_size)
    
    def test_load_data(self):
        """Test data loading functionality."""
        # Create sample dataset structure
        self.classifier.prepare_sample_data()
        
        # Test data loading
        train_ds, test_ds = self.classifier.load_data()
        
        # Check datasets are returned and not None
        self.assertIsNotNone(train_ds)
        self.assertIsNotNone(test_ds)
        
        # Check datasets have the expected structure
        self.assertTrue(hasattr(train_ds, 'element_spec'))
        self.assertTrue(hasattr(test_ds, 'element_spec'))
    
    def test_save_and_load_model(self):
        """Test model saving and loading."""
        # Create and save model
        self.classifier.create_model()
        model_path = 'test_model.h5'
        self.classifier.save_model(model_path)
        
        # Check file exists
        self.assertTrue(os.path.exists(model_path))
        
        # Create new classifier and load model
        new_classifier = FruitClassifier()
        new_classifier.load_model(model_path)
        
        # Check model is loaded
        self.assertIsNotNone(new_classifier.model)
        
        # Clean up
        os.remove(model_path)
    
    def test_predict_fruit_without_model(self):
        """Test prediction without trained model."""
        # Create a dummy image
        img_path = 'test_image.png'
        img = Image.new('RGB', (64, 64), color='red')
        img.save(img_path)
        
        try:
            result = self.classifier.predict_fruit(img_path)
            self.assertIsNone(result)
        finally:
            os.remove(img_path)
    
    def test_predict_fruit_with_model(self):
        """Test prediction with model."""
        # Create model
        self.classifier.create_model()
        
        # Create a test image
        img_path = 'test_image.png'
        img = Image.new('RGB', (64, 64), color='red')
        img.save(img_path)
        
        try:
            # Mock the model prediction
            with patch.object(self.classifier.model, 'predict') as mock_predict:
                # Mock prediction result
                mock_predict.return_value = np.array([[0.1, 0.8, 0.05, 0.03, 0.02]])
                
                fruit_name, confidence = self.classifier.predict_fruit(img_path)
                
                # Check results
                self.assertEqual(fruit_name, 'banana')  # Index 1 has highest probability
                self.assertAlmostEqual(confidence, 0.8, places=2)
                
        finally:
            os.remove(img_path)
    
    def test_class_names_consistency(self):
        """Test that class names are consistent."""
        expected_classes = ['apple', 'banana', 'orange', 'grape', 'strawberry']
        self.assertEqual(self.classifier.class_names, expected_classes)
        self.assertEqual(len(self.classifier.class_names), self.classifier.num_classes)

class TestFruitClassifierIntegration(unittest.TestCase):
    """Integration tests for the complete workflow."""
    
    def setUp(self):
        self.classifier = FruitClassifier(img_size=(32, 32))  # Smaller for faster testing
        
    def tearDown(self):
        # Clean up
        if os.path.exists('dataset'):
            shutil.rmtree('dataset')
        for file in ['fruit_classifier_model.h5']:
            if os.path.exists(file):
                os.remove(file)
    
    @patch('tensorflow.keras.Sequential.fit')
    def test_complete_workflow(self, mock_fit):
        """Test the complete training workflow."""
        # Mock training to avoid actual training
        mock_history = MagicMock()
        mock_fit.return_value = mock_history
        
        # Create dataset
        self.classifier.prepare_sample_data()
        
        # Create model
        model = self.classifier.create_model()
        self.assertIsNotNone(model)
        
        # Mock training
        history = self.classifier.train_model(epochs=1)
        self.assertEqual(history, mock_history)
        
        # Test dataset exists
        self.assertTrue(os.path.exists('dataset/train'))
        self.assertTrue(os.path.exists('dataset/test'))

def run_tests():
    """Run all tests and return results."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestFruitClassifier))
    suite.addTests(loader.loadTestsFromTestCase(TestFruitClassifierIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result

if __name__ == '__main__':
    print("Running Fruit Classifier Unit Tests")
    print("=" * 50)
    
    result = run_tests()
    
    print("\n" + "=" * 50)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("All tests passed!")
    else:
        print("Some tests failed!")
        
    print("=" * 50)