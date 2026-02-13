
# Flask App for Dog Thermal CNN Classifier

import os
from flask import Flask, request, render_template, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import json

# Configuration
MODEL_PATH = r'c:\CNN\dog_thermal_classifier.h5'
MODEL_INFO_PATH = r'c:\CNN\model_info.json'
UPLOAD_FOLDER = r'c:\CNN\static\uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMG_SIZE = 224

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and metadata
print("Loading model...")
model = keras.models.load_model(MODEL_PATH)

if os.path.exists(MODEL_INFO_PATH):
    with open(MODEL_INFO_PATH, 'r') as f:
        model_info = json.load(f)
        class_indices = model_info.get('class_indices', {})
        # Create reverse mapping: index -> class name
        idx_to_class = {v: k for k, v in class_indices.items()}
else:
    # Fallback if no info file
    idx_to_class = {0: 'dog', 1: 'dogs_person', 2: 'person'}

print("Model loaded successfully!")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(img_path):
    # Load and preprocess image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    
    predicted_class = idx_to_class.get(predicted_class_idx, f"Class_{predicted_class_idx}")
    
    # Format all probabilities
    all_probs = {idx_to_class.get(i, f"Class_{i}"): float(prob) 
                 for i, prob in enumerate(predictions[0])}
    
    return {
        'class': predicted_class,
        'confidence': float(confidence),
        'probabilities': all_probs
    }

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if the post request has the file part
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Make prediction
            result = predict_image(filepath)
            
            return render_template('index.html', 
                                   filename=filename, 
                                   result=result)
    
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        result = predict_image(filepath)
        return jsonify(result)
        
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    print("Starting Flask server at http://127.0.0.1:5001")
    app.run(debug=True, port=5001)
