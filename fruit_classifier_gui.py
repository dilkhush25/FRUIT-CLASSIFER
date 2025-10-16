import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
import os
from fruit_classifier import FruitClassifier

class FruitClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Fruit Classifier - CNN Model")
        self.root.geometry("600x500")
        
        self.classifier = FruitClassifier()
        self.current_image = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Fruit Classifier using CNN", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Model section
        model_frame = ttk.LabelFrame(main_frame, text="Model Training", padding="10")
        model_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Button(model_frame, text="Create Sample Dataset", 
                  command=self.create_dataset).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(model_frame, text="Train Model", 
                  command=self.train_model).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(model_frame, text="Load Trained Model", 
                  command=self.load_model).pack(side=tk.LEFT)
        
        # Image section
        image_frame = ttk.LabelFrame(main_frame, text="Image Classification", padding="10")
        image_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Button(image_frame, text="Select Image", 
                  command=self.select_image).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(image_frame, text="Classify Image", 
                  command=self.classify_image).pack(side=tk.LEFT)
        
        # Image display
        self.image_label = ttk.Label(main_frame, text="No image selected", 
                                    background="lightgray", anchor="center")
        self.image_label.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), 
                             padx=(0, 10), pady=(0, 10))
        
        # Results section
        results_frame = ttk.LabelFrame(main_frame, text="Results", padding="10")
        results_frame.grid(row=3, column=1, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Prediction result
        ttk.Label(results_frame, text="Predicted Fruit:").grid(row=0, column=0, sticky=tk.W)
        self.prediction_var = tk.StringVar(value="None")
        ttk.Label(results_frame, textvariable=self.prediction_var, 
                 font=("Arial", 12, "bold")).grid(row=0, column=1, sticky=tk.W, padx=(10, 0))
        
        # Confidence
        ttk.Label(results_frame, text="Confidence:").grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        self.confidence_var = tk.StringVar(value="0%")
        ttk.Label(results_frame, textvariable=self.confidence_var).grid(row=1, column=1, sticky=tk.W, padx=(10, 0), pady=(5, 0))
        
        # Progress bar
        self.progress = ttk.Progressbar(results_frame, mode='indeterminate')
        self.progress.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Status text
        self.status_text = tk.Text(results_frame, height=8, width=40)
        self.status_text.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # Scrollbar for status text
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.status_text.yview)
        scrollbar.grid(row=3, column=2, sticky=(tk.N, tk.S), pady=(10, 0))
        self.status_text.configure(yscrollcommand=scrollbar.set)
        
        # Configure grid weights for resizing
        main_frame.rowconfigure(3, weight=1)
        results_frame.columnconfigure(1, weight=1)
        results_frame.rowconfigure(3, weight=1)
        
    def log_status(self, message):
        """Add message to status text"""
        self.status_text.insert(tk.END, f"{message}\n")
        self.status_text.see(tk.END)
        self.root.update()
        
    def create_dataset(self):
        """Create sample dataset in a separate thread"""
        def create_data():
            self.progress.start()
            self.log_status("Creating sample dataset...")
            try:
                # Clear any existing dataset first
                import shutil
                if os.path.exists('dataset'):
                    shutil.rmtree('dataset')
                    self.log_status("Cleared existing dataset")
                
                self.classifier.prepare_sample_data()
                self.log_status("Sample dataset created successfully!")
            except Exception as e:
                self.log_status(f"Error creating dataset: {str(e)}")
                import traceback
                self.log_status(f"Details: {traceback.format_exc()}")
            finally:
                self.progress.stop()
        
        threading.Thread(target=create_data, daemon=True).start()
        
    def train_model(self):
        """Train model in a separate thread"""
        def train():
            self.progress.start()
            self.log_status("Starting model training...")
            try:
                # Check if dataset exists
                if not os.path.exists('dataset/train') or not os.path.exists('dataset/test'):
                    self.log_status("Dataset not found. Creating dataset first...")
                    self.classifier.prepare_sample_data()
                
                self.classifier.create_model()
                self.log_status("Model architecture created")
                
                history = self.classifier.train_model(epochs=10)
                self.log_status("Model training completed!")
                
                # Evaluate model
                accuracy, loss = self.classifier.evaluate_model()
                self.log_status(f"Model accuracy: {accuracy:.4f}")
                
                # Save model
                self.classifier.save_model()
                self.log_status("Model saved successfully!")
                
            except Exception as e:
                self.log_status(f"Error during training: {str(e)}")
                import traceback
                self.log_status(f"Details: {traceback.format_exc()}")
            finally:
                self.progress.stop()
        
        threading.Thread(target=train, daemon=True).start()
        
    def load_model(self):
        """Load a pre-trained model"""
        try:
            self.classifier.load_model()
            self.log_status("✓ Model loaded successfully!")
        except Exception as e:
            self.log_status(f"✗ Error loading model: {str(e)}")
            
    def select_image(self):
        """Select an image file for classification"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        
        if file_path:
            try:
                # Load and display image
                image = Image.open(file_path)
                # Resize for display
                display_size = (200, 200)
                image.thumbnail(display_size, Image.Resampling.LANCZOS)
                
                photo = ImageTk.PhotoImage(image)
                self.image_label.configure(image=photo, text="")
                self.image_label.image = photo  # Keep a reference
                
                self.current_image = file_path
                self.log_status(f"Image loaded: {os.path.basename(file_path)}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
                
    def classify_image(self):
        """Classify the selected image"""
        if not self.current_image:
            messagebox.showwarning("Warning", "Please select an image first!")
            return
            
        if self.classifier.model is None:
            messagebox.showwarning("Warning", "Please train or load a model first!")
            return
            
        def classify():
            self.progress.start()
            try:
                self.log_status("Classifying image...")
                result = self.classifier.predict_fruit(self.current_image)
                
                if result is None:
                    self.log_status("Error: Could not classify image")
                    self.prediction_var.set("Error")
                    self.confidence_var.set("0%")
                else:
                    fruit_name, confidence = result
                    self.prediction_var.set(fruit_name.title())
                    self.confidence_var.set(f"{confidence:.2%}")
                    self.log_status(f"Prediction: {fruit_name.title()} ({confidence:.2%} confidence)")
                
            except Exception as e:
                self.log_status(f"Error during classification: {str(e)}")
                import traceback
                self.log_status(f"Details: {traceback.format_exc()}")
            finally:
                self.progress.stop()
        
        threading.Thread(target=classify, daemon=True).start()

def main():
    root = tk.Tk()
    app = FruitClassifierGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()