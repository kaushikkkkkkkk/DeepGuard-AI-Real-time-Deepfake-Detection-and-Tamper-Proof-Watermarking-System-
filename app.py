from flask import Flask, request, render_template, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
import tensorflow as tf
import numpy as np
import cv2
import os
from datetime import datetime

# Disable eager execution for TF 1.x
tf.compat.v1.disable_eager_execution()

# Initialize Flask
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

# Create uploads directory if it doesn't exist
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Class labels
classes = ["fake", "real"]

# Start session and load model within the same graph/session context
graph = tf.Graph()
with graph.as_default():
    session = tf.compat.v1.Session()
    with session.as_default():
        tf.compat.v1.keras.backend.set_session(session)
        model = tf.keras.models.load_model("model.h5")

def get_manipulated_regions(image_path):
    """Detect manipulated regions in the image using edge detection and contour analysis"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply edge detection
    edges = cv2.Canny(gray, 100, 200)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter and process contours
    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > 50 and h > 50:  # Filter out small regions
            # Calculate relative coordinates (percentage of image size)
            rel_x = (x / image.shape[1]) * 100
            rel_y = (y / image.shape[0]) * 100
            rel_w = (w / image.shape[1]) * 100
            rel_h = (h / image.shape[0]) * 100
            
            regions.append({
                'x': rel_x,
                'y': rel_y,
                'width': rel_w,
                'height': rel_h,
                'label': 'Manipulated Region'
            })
    
    return regions

# Image preprocessing
def preprocess_image(img_path):
    image = cv2.imread(img_path)
    if image is None:
        raise ValueError(f"Failed to load image from {img_path}")
    image = cv2.resize(image, (96, 96))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def add_watermark(image_path):
    """Add a DEEPFAKE watermark to the image"""
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        return False
    
    # Get image dimensions
    height, width = image.shape[:2]
    
    # Create text properties
    text = "DEEPFAKE"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 3
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Calculate position (bottom right corner with padding)
    padding = 20
    x = width - text_width - padding
    y = height - padding
    
    # Create a semi-transparent overlay
    overlay = image.copy()
    cv2.rectangle(overlay, (x - 10, y - text_height - 10), 
                 (x + text_width + 10, y + 10), 
                 (0, 0, 255), -1)  # Red background
    
    # Add text
    cv2.putText(overlay, text, (x, y), font, font_scale, 
                (255, 255, 255), thickness)  # White text
    
    # Blend the overlay with the original image
    alpha = 0.7  # Transparency factor
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    
    # Save the watermarked image
    cv2.imwrite(image_path, image)
    return True

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files or request.files['file'].filename == '':
        return redirect(url_for('index'))

    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        input_image = preprocess_image(filepath)

        with graph.as_default():
            with session.as_default():
                tf.compat.v1.keras.backend.set_session(session)
                prediction = model.predict(input_image)
                predicted_class = np.argmax(prediction, axis=1)[0]
                confidence = prediction[0][predicted_class]
                label = classes[predicted_class]

        # Get manipulated regions if the image is predicted as fake
        tags = []
        if label == 'fake':
            tags = get_manipulated_regions(filepath)
            # Add watermark to fake images
            add_watermark(filepath)

    except Exception as e:
        return f"Prediction failed: {str(e)}"

    return render_template('result.html', 
                         label=label.title(), 
                         confidence=round(confidence * 100, 2), 
                         filename=filename,
                         timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                         tags=tags)

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)
