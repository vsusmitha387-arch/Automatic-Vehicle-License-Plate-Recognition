from flask import Flask, render_template, request, jsonify, redirect, url_for, session, send_file
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import os
import cv2
import numpy as np
from datetime import datetime
import csv
import uuid
from werkzeug.utils import secure_filename
from detector import LicensePlateDetector
from ocr import OCRProcessor
from utils import preprocess_image, save_results

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'

# Flask-Login setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User class for authentication
class User(UserMixin):
    def __init__(self, id, username, password):
        self.id = id
        self.username = username
        self.password = password

# Dummy users (in production, use database)
users = {
    'admin': User('1', 'admin', 'admin123'),
    'user': User('2', 'user', 'user123')
}

@login_manager.user_loader
def load_user(user_id):
    for user in users.values():
        if user.id == user_id:
            return user
    return None

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
RESULTS_FILE = 'results.csv'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize components
detector = LicensePlateDetector()
ocr_processor = OCRProcessor()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    if current_user.is_authenticated:
        return render_template('index.html')
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in users and users[username].password == password:
            login_user(users[username])
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid credentials')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/detect', methods=['POST'])
@login_required
def detect_plate():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        unique_filename = str(uuid.uuid4()) + '_' + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        # Process image
        image = cv2.imread(filepath)
        if image is None:
            return jsonify({'error': 'Could not read image'}), 400
        
        # Preprocess image
        processed_image = preprocess_image(image)
        
        # Detect license plates
        plates = detector.detect(processed_image)
        
        if not plates:
            # Try with original image as fallback
            plates = detector.detect(image)
            
        if not plates:
            return jsonify({'error': 'No license plate detected'}), 400
        
        # Process first detected plate
        plate_bbox = plates[0]
        x1, y1, x2, y2, confidence = plate_bbox
        
        # Extract plate region
        plate_region = image[y1:y2, x1:x2]
        
        # Apply OCR
        plate_text, ocr_confidence = ocr_processor.extract_text(plate_region)
        
        print(f"OCR extracted: '{plate_text}' with confidence: {ocr_confidence}")
        
        if not plate_text or len(plate_text.strip()) < 2:
            print("OCR failed, trying with enhanced preprocessing...")
            # Try with enhanced OCR
            plate_text, ocr_confidence = ocr_processor.extract_text_multiple_attempts(plate_region)
            print(f"Enhanced OCR extracted: '{plate_text}' with confidence: {ocr_confidence}")
        
        if not plate_text or len(plate_text.strip()) < 2:
            print("OCR still failed, trying with different preprocessing...")
            # Try with original plate region
            plate_text, ocr_confidence = ocr_processor.extract_text(image[y1:y2, x1:x2])
            print(f"Original OCR extracted: '{plate_text}' with confidence: {ocr_confidence}")
        
        if not plate_text or len(plate_text.strip()) < 2:
            # Save the plate region for debugging
            debug_filename = f"debug_plate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(debug_filename, plate_region)
            print(f"Debug: Saved plate region to {debug_filename}")
            return jsonify({'error': 'Could not read license plate text. The plate region may be too small or unclear.'}), 400
        
        # Create result image with bounding box
        result_image = image.copy()
        cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(result_image, plate_text, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Save result image
        result_filename = 'result_' + unique_filename
        result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
        cv2.imwrite(result_path, result_image)
        
        # Save results to CSV
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        save_results(plate_text, timestamp, confidence, ocr_confidence, RESULTS_FILE)
        
        # Convert result image to base64 for display
        import base64
        with open(result_path, 'rb') as img_file:
            result_base64 = base64.b64encode(img_file.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'plate_number': plate_text,
            'confidence': confidence,
            'ocr_confidence': ocr_confidence,
            'timestamp': timestamp,
            'result_image': f'data:image/jpeg;base64,{result_base64}'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/webcam')
@login_required
def webcam():
    return render_template('webcam.html')

@app.route('/download_results')
@login_required
def download_results():
    try:
        return send_file(RESULTS_FILE, as_attachment=True)
    except FileNotFoundError:
        return jsonify({'error': 'Results file not found'}), 404

@app.route('/results')
@login_required
def get_results():
    try:
        results = []
        if os.path.exists(RESULTS_FILE):
            with open(RESULTS_FILE, 'r', newline='', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                results = list(reader)
        return jsonify({'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create upload directory if it doesn't exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    # Initialize CSV file with headers if it doesn't exist
    if not os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Plate Number', 'Timestamp', 'Detection Confidence', 'OCR Confidence'])
    
    print("Starting ALPR System...")
    print("Login credentials:")
    print("  Admin: username='admin', password='admin123'")
    print("  User:  username='user', password='user123'")
    print("\nAccess the application at: http://127.0.0.1:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
