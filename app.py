from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import os

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# ── Load model and class names ────────────────────────────
model = tf.keras.models.load_model('best_model.h5')

with open('class_indices.json', 'r') as f:
    class_indices = json.load(f)

idx_to_class = {v: k for k, v in class_indices.items()}

# ── Department routing
DEPARTMENT_MAP = {
    "pothole": {
        "department": "Roads & Infrastructure Department",
        "contact":    "roads@karachi.gov.pk",
        "phone":      "021-99251000",
        "priority":   "High",
        "action":     "Road repair team dispatched within 48 hours",
        "color":      "#D85A30"
    },
    "garbage": {
        "department": "Solid Waste Management Department",
        "contact":    "swm@karachi.gov.pk",
        "phone":      "021-99251001",
        "priority":   "Medium",
        "action":     "Garbage collection team scheduled within 24 hours",
        "color":      "#639922"
    },
    "open_manhole": {
        "department": "Water & Sewerage Board",
        "contact":    "kwsb@karachi.gov.pk",
        "phone":      "021-99251002",
        "priority":   "Critical",
        "action":     "Emergency response team dispatched immediately",
        "color":      "#A32D2D"
    }
}

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_hazard(image_bytes):
    img_array = preprocess_image(image_bytes)
    predictions = model.predict(img_array)[0]
    predicted_idx = int(np.argmax(predictions))
    confidence = float(np.max(predictions)) * 100
    predicted_class = idx_to_class[predicted_idx]
    all_scores = {
        idx_to_class[i]: round(float(predictions[i]) * 100, 2)
        for i in range(len(predictions))
    }
    return predicted_class, confidence, all_scores

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    allowed = {'png', 'jpg', 'jpeg', 'webp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': 'Invalid file type'}), 400
    image_bytes = file.read()
    hazard_class, confidence, all_scores = predict_hazard(image_bytes)
    department_info = DEPARTMENT_MAP.get(hazard_class, {})
    result = {
        'hazard_type':  hazard_class.replace('_', ' ').title(),
        'hazard_key':   hazard_class,
        'confidence':   round(confidence, 2),
        'all_scores':   all_scores,
        'department':   department_info.get('department', 'Unknown'),
        'contact':      department_info.get('contact',    'N/A'),
        'phone':        department_info.get('phone',      'N/A'),
        'priority':     department_info.get('priority',   'Medium'),
        'action':       department_info.get('action',     'Registered'),
        'color':        department_info.get('color',      '#333')
    }
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 