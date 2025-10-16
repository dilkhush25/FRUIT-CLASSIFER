import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
import os
from fruit_classifier import FruitClassifier

class FruitClassifierMainUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Fruit Classifier - Main UI")
        self.root.geometry("500x400")
        
        self.classifier = FruitClassifier()
        self.current_image = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="🍎 Fruit Classifier", 
                               font=("Arial", 18, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Quick actions frame
        actions_frame = ttk.LabelFrame(main_frame, text="Quick Actions", padding="10")
        actions_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 15))
        
        ttk.Button(actions_frame, text="Create Dataset", 
                  command=self.create_dataset, width=15).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(actions_frame, text="Train Model", 
                  command=self.train_model, width=15).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(actions_frame, text="Load Model", 
                  command=self.load_model, width=15).pack(side=tk.LEFT)
        
        # Image selection frame
        image_frame = ttk.LabelFrame(main_frame, text="Image Classification", padding="10")
        image_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 15))
        
        ttk.Button(image_frame, text="Select Image", 
                  command=self.select_image, width=20).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(image_frame, text="Classify", 
                  command=self.classify_image, width=20).pack(side=tk.LEFT)
        
        # Image display
        self.image_label = ttk.Label(main_frame, text="No image selected", 
                                    background="lightgray", anchor="center")
        self.image_label.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), 
                             padx=(0, 10), pady=(0, 15))
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="Results", padding="10")
        results_frame.grid(row=3, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Prediction result
        ttk.Label(results_frame, text="Predicted Fruit:", font=("Arial", 10, "bold")).grid(row=0, column=0, sticky=tk.W)
        self.prediction_var = tk.StringVar(value="None")
        ttk.Label(results_frame, textvariable=self.prediction_var, 
                 font=("Arial", 14, "bold"), foreground="blue").grid(row=1, column=0, sticky=tk.W, pady=(5, 10))
        
        # Confidence
        ttk.Label(results_frame, text="Confidence:", font=("Arial", 10, "bold")).grid(row=2, column=0, sticky=tk.W)
        self.confidence_var = tk.StringVar(value="0%")
        ttk.Label(results_frame, textvariable=self.confidence_var, 
                 font=("Arial", 12), foreground="green").grid(row=3, column=0, sticky=tk.W, pady=(5, 10))
        
        # Status
        ttk.Label(results_frame, text="Status:", font=("Arial", 10, "bold")).grid(row=4, column=0, sticky=tk.W)
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(results_frame, textvariable=self.status_var).grid(row=5, column=0, sticky=tk.W, pady=(5, 0))
        
        # Progress bar
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Configure grid weights for resizing
        main_frame.rowconfigure(3, weight=1)
        
    def create_dataset(self):
        """Create sample dataset"""
        def create_data():
            self.progress.start()
            self.status_var.set("Creating dataset...")
            try:
                self.classifier.prepare_sample_data()
                self.status_var.set("Dataset created successfully!")
                messagebox.showinfo("Success", "Sample dataset created!")
            except Exception as e:
                self.status_var.set(f"Error: {str(e)}")
                messagebox.showerror("Error", f"Failed to create dataset: {str(e)}")
            finally:
                self.progress.stop()
        
        threading.Thread(target=create_data, daemon=True).start()
        
    def train_model(self):
        """Train the CNN model"""
        def train():
            self.progress.start()
            self.status_var.set("Training model...")
            try:
                # Check if dataset exists
                if not os.path.exists('dataset/train'):
                    self.status_var.set("Creating dataset first...")
                    self.classifier.prepare_sample_data()
                
                self.classifier.create_model()
                self.status_var.set("Training in progress...")
                
                history = self.classifier.train_model(epochs=10)
                
                # Evaluate model
                accuracy, loss = self.classifier.evaluate_model()
                
                # Save model
                self.classifier.save_model()
                
                self.status_var.set(f"Training complete! Accuracy: {accuracy:.2%}")
                messagebox.showinfo("Success", f"Model trained successfully!\nAccuracy: {accuracy:.2%}")
                
            except Exception as e:
                self.status_var.set(f"Training failed: {str(e)}")
                messagebox.showerror("Error", f"Training failed: {str(e)}")
            finally:
                self.progress.stop()
        
        threading.Thread(target=train, daemon=True).start()
        
    def load_model(self):
        """Load a pre-trained model"""
        try:
            self.classifier.load_model()
            self.status_var.set("Model loaded successfully!")
            messagebox.showinfo("Success", "Model loaded successfully!")
        except Exception as e:
            self.status_var.set(f"Failed to load model: {str(e)}")
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            
    def select_image(self):
        """Select an image file for classification"""
        file_path = filedialog.askopenfilename(
            title="Select Fruit Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        
        if file_path:
            try:
                # Load and display image
                image = Image.open(file_path)
                # Resize for display
                display_size = (150, 150)
                image.thumbnail(display_size, Image.Resampling.LANCZOS)
                
                photo = ImageTk.PhotoImage(image)
                self.image_label.configure(image=photo, text="")
                self.image_label.image = photo  # Keep a reference
                
                self.current_image = file_path
                self.status_var.set(f"Image loaded: {os.path.basename(file_path)}")
                
                # Reset prediction
                self.prediction_var.set("None")
                self.confidence_var.set("0%")
                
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
            self.status_var.set("Classifying image...")
            try:
                result = self.classifier.predict_fruit(self.current_image)
                
                if result is None:
                    self.status_var.set("Classification failed")
                    self.prediction_var.set("Error")
                    self.confidence_var.set("0%")
                else:
                    fruit_name, confidence = result
                    self.prediction_var.set(fruit_name.title())
                    self.confidence_var.set(f"{confidence:.1%}")
                    self.status_var.set("Classification complete!")
                
            except Exception as e:
                self.status_var.set(f"Error: {str(e)}")
                messagebox.showerror("Error", f"Classification failed: {str(e)}")
            finally:
                self.progress.stop()
        
        threading.Thread(target=classify, daemon=True).start()

def main():
    root = tk.Tk()
    app = FruitClassifierMainUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()