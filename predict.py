"""
Inference script for Dog Thermal CNN Classifier
Use this script to make predictions on new images
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import json
import sys

# Configuration
MODEL_PATH = r'c:\CNN\dog_thermal_classifier.h5'
MODEL_INFO_PATH = r'c:\CNN\model_info.json'
IMG_SIZE = 224

def load_model_and_info():
    """Load the trained model and its metadata"""
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Please train the model first by running train_cnn_model.py")
        return None, None
    
    print("Loading model...")
    model = keras.models.load_model(MODEL_PATH)
    
    if os.path.exists(MODEL_INFO_PATH):
        with open(MODEL_INFO_PATH, 'r') as f:
            model_info = json.load(f)
    else:
        model_info = {}
    
    return model, model_info

def predict_image(model, img_path, class_indices):
    """Make prediction on a single image"""
    if not os.path.exists(img_path):
        print(f"Error: Image not found at {img_path}")
        return None
    
    # Load and preprocess image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    
    # Get class name
    idx_to_class = {v: k for k, v in class_indices.items()}
    predicted_class = idx_to_class.get(predicted_class_idx, f"Class_{predicted_class_idx}")
    
    return {
        'predicted_class': predicted_class,
        'confidence': float(confidence),
        'all_probabilities': {idx_to_class.get(i, f"Class_{i}"): float(prob) 
                             for i, prob in enumerate(predictions[0])}
    }

def main():
    """Main function for inference"""
    print("=" * 60)
    print("Dog Thermal CNN Classifier - Inference")
    print("=" * 60)
    
    # Load model
    model, model_info = load_model_and_info()
    if model is None:
        return
    
    print(f"Model loaded successfully!")
    if model_info:
        print(f"Test Accuracy: {model_info.get('test_accuracy', 'N/A')}")
        print(f"Number of classes: {model_info.get('num_classes', 'N/A')}")
    
    class_indices = model_info.get('class_indices', {})
    
    # Check if image path provided as argument
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        print(f"\nPredicting for: {img_path}")
        result = predict_image(model, img_path, class_indices)
        
        if result:
            print("\n" + "=" * 60)
            print("PREDICTION RESULT")
            print("=" * 60)
            print(f"Predicted Class: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']*100:.2f}%")
            print("\nAll Class Probabilities:")
            for class_name, prob in sorted(result['all_probabilities'].items(), 
                                          key=lambda x: x[1], reverse=True):
                print(f"  {class_name}: {prob*100:.2f}%")
    else:
        print("\nUsage: python predict.py <path_to_image>")
        print("Example: python predict.py c:\\CNN\\test\\image.jpg")

if __name__ == "__main__":
    main()
