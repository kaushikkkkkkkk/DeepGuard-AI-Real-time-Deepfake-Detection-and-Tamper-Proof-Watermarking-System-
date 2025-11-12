from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import os
import requests
from io import BytesIO
from datetime import datetime
import base64

# Disable eager execution for TF 1.x
tf.compat.v1.disable_eager_execution()

# Initialize Flask
app = Flask(__name__)

# Create uploads directory if it doesn't exist
UPLOAD_FOLDER = 'temp_uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Class labels
classes = ["fake", "real"]

# Start session and load model within the same graph/session context
graph = tf.Graph()
with graph.as_default():
    session = tf.compat.v1.Session()
    with session.as_default():
        tf.compat.v1.keras.backend.set_session(session)
        model = tf.keras.models.load_model("model.h5")

def download_image(url):
    """Download image from URL"""
    try:
        # Handle Google Images URLs
        if 'google.com/url' in url:
            # First get the redirect URL
            response = requests.get(url, verify=False, timeout=10, allow_redirects=True)
            # Get the final URL after all redirects
            final_url = response.url
            if not final_url.endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                raise Exception("URL does not point to a direct image file")
            url = final_url

        # Download the actual image
        response = requests.get(url, verify=False, timeout=10)
        response.raise_for_status()
        
        # Check if the response is actually an image
        content_type = response.headers.get('content-type', '').lower()
        if not any(img_type in content_type for img_type in ['image/jpeg', 'image/png', 'image/gif', 'image/bmp']):
            raise Exception(f"URL does not point to an image. Content-Type: {content_type}")
            
        return BytesIO(response.content)
    except requests.exceptions.RequestException as e:
        raise Exception(f"Failed to download image: {str(e)}")
    except Exception as e:
        raise Exception(f"Error processing image: {str(e)}")

def add_watermark(image):
    """Add a DEEPFAKE watermark to the image"""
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
    
    return image

def preprocess_image(image_data):
    """Preprocess image for model input"""
    try:
        # Convert BytesIO to numpy array
        nparr = np.frombuffer(image_data.getvalue(), np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise Exception("Failed to decode image. Please check if the URL points to a valid image.")
        
        # Check if image is empty
        if image.size == 0:
            raise Exception("Image is empty")
            
        # Check image dimensions
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise Exception("Invalid image dimensions")
        
        # Resize and preprocess
        try:
            image = cv2.resize(image, (96, 96))
        except cv2.error as e:
            raise Exception(f"Failed to resize image: {str(e)}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = np.expand_dims(image, 0)
        return image
    except Exception as e:
        raise Exception(f"Error preprocessing image: {str(e)}")

def image_to_base64(image):
    """Convert image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')

def process_base64_image(base64_string):
    """Process base64 encoded image data"""
    try:
        # Remove the data URL prefix if present
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
            
        # Decode base64 string
        image_data = base64.b64decode(base64_string)
        return BytesIO(image_data)
    except Exception as e:
        raise Exception(f"Failed to process base64 image: {str(e)}")

@app.route('/api/detect', methods=['POST'])
def detect_deepfake():
    try:
        # Get request data
        data = request.get_json()
        if not data:
            return jsonify({
                'error': 'Missing request data'
            }), 400

        # Check if we have image_url or base64 image
        if 'image_url' in data:
            image_url = data['image_url']
            
            # Validate URL
            if not image_url.startswith(('http://', 'https://')):
                return jsonify({
                    'error': 'Invalid URL format. URL must start with http:// or https://'
                }), 400
                
            # Check if it's a Google Images URL
            if 'google.com/url' in image_url:
                return jsonify({
                    'error': 'Please use the direct image URL instead of Google Images URL. Right-click on the image and select "Copy image address"'
                }), 400
            
            # Download image
            image_data = download_image(image_url)
            
        elif 'image_data' in data:
            # Process base64 image
            image_data = process_base64_image(data['image_data'])
        else:
            return jsonify({
                'error': 'Missing image_url or image_data in request'
            }), 400
        
        # Preprocess image
        input_image = preprocess_image(image_data)
        
        # Make prediction
        with graph.as_default():
            with session.as_default():
                tf.compat.v1.keras.backend.set_session(session)
                prediction = model.predict(input_image)
                predicted_class = np.argmax(prediction, axis=1)[0]
                confidence = prediction[0][predicted_class]
                label = classes[predicted_class]

        # Process image for response
        nparr = np.frombuffer(image_data.getvalue(), np.uint8)
        result_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if result_image is None:
            raise Exception("Failed to process image for response")
        
        # Add watermark if fake
        if label == 'fake':
            result_image = add_watermark(result_image)
        
        # Convert result image to base64
        result_image_base64 = image_to_base64(result_image)

        # Prepare response
        response = {
            'deepfake': 'yes' if label == 'fake' else 'no',
            'confidence': float(confidence),
            'resultant_image': result_image_base64,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3000) 