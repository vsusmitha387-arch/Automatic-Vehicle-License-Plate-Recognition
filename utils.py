import cv2
import numpy as np
import csv
import os
from datetime import datetime
import imutils

def preprocess_image(image):
    """
    Preprocess input image for better license plate detection
    
    Args:
        image: Input image (numpy array)
        
    Returns:
        Preprocessed image
    """
    try:
        # Resize if image is too large
        height, width = image.shape[:2]
        if max(height, width) > 1200:
            scale = 1200 / max(height, width)
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        
        # Convert to LAB color space for better contrast enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge channels back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Denoise the image
        denoised = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
        
        # Sharpen the image
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        return sharpened
        
    except Exception as e:
        print(f"Error in image preprocessing: {e}")
        return image

def correct_perspective(image, points):
    """
    Correct perspective distortion given four points
    
    Args:
        image: Input image
        points: Four corner points of the license plate
        
    Returns:
        Perspective-corrected image
    """
    try:
        # Convert points to proper format
        pts = np.array(points, dtype="float32")
        
        # Order the points: top-left, top-right, bottom-right, bottom-left
        rect = order_points(pts)
        
        # Get the width and height of the transformed image
        (tl, tr, br, bl) = rect
        
        # Calculate width
        width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        max_width = max(int(width_a), int(width_b))
        
        # Calculate height
        height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        max_height = max(int(height_a), int(height_b))
        
        # Destination points for the transform
        dst = np.array([
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1]], dtype="float32")
        
        # Compute the perspective transform matrix
        M = cv2.getPerspectiveTransform(rect, dst)
        
        # Apply the transform
        warped = cv2.warpPerspective(image, M, (max_width, max_height))
        
        return warped
        
    except Exception as e:
        print(f"Error in perspective correction: {e}")
        return image

def order_points(pts):
    """
    Order points in consistent manner: top-left, top-right, bottom-right, bottom-left
    """
    # Initialize the ordered coordinates
    rect = np.zeros((4, 2), dtype="float32")
    
    # Sum of points (top-left has smallest sum, bottom-right has largest)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    # Difference of points (top-right has smallest difference, bottom-left has largest)
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    return rect

def enhance_plate_region(plate_image):
    """
    Enhance the license plate region for better OCR
    """
    try:
        # Convert to grayscale
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image
        
        # Resize to standard size
        target_height = 100
        h, w = gray.shape
        if h > 0:
            scale = target_height / h
            new_width = int(w * scale)
            gray = cv2.resize(gray, (new_width, target_height), interpolation=cv2.INTER_CUBIC)
        
        # Apply adaptive threshold
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        
        # Remove noise
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
        
    except Exception as e:
        print(f"Error in plate enhancement: {e}")
        return plate_image

def save_results(plate_number, timestamp, detection_confidence, ocr_confidence, filename):
    """
    Save detection results to CSV file
    
    Args:
        plate_number: Detected license plate number
        timestamp: Detection timestamp
        detection_confidence: Detection confidence score
        ocr_confidence: OCR confidence score
        filename: CSV filename to save results
    """
    try:
        # Check if file exists to determine if we need to write headers
        file_exists = os.path.exists(filename)
        
        with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['Plate Number', 'Timestamp', 'Detection Confidence', 'OCR Confidence']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # Write header if file is new
            if not file_exists:
                writer.writeheader()
            
            # Write the result
            writer.writerow({
                'Plate Number': plate_number,
                'Timestamp': timestamp,
                'Detection Confidence': f"{detection_confidence:.2f}",
                'OCR Confidence': f"{ocr_confidence:.2f}"
            })
        
        print(f"Results saved to {filename}")
        
    except Exception as e:
        print(f"Error saving results: {e}")

def is_duplicate_detection(plate_number, filename, time_threshold_minutes=5):
    """
    Check if the detected plate number is a duplicate within the time threshold
    
    Args:
        plate_number: Detected license plate number
        filename: CSV filename to check
        time_threshold_minutes: Time threshold in minutes
        
    Returns:
        True if duplicate, False otherwise
    """
    try:
        if not os.path.exists(filename):
            return False
        
        current_time = datetime.now()
        
        with open(filename, 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            
            for row in reader:
                if row['Plate Number'] == plate_number:
                    # Parse timestamp from CSV
                    try:
                        record_time = datetime.strptime(row['Timestamp'], '%Y-%m-%d %H:%M:%S')
                        time_diff = (current_time - record_time).total_seconds() / 60
                        
                        if time_diff <= time_threshold_minutes:
                            return True
                    except ValueError:
                        continue
        
        return False
        
    except Exception as e:
        print(f"Error checking duplicate detection: {e}")
        return False

def draw_detection_box(image, bbox, plate_text, confidence):
    """
    Draw bounding box and text on the image
    
    Args:
        image: Input image
        bbox: Bounding box coordinates (x1, y1, x2, y2)
        plate_text: Detected plate text
        confidence: Confidence score
        
    Returns:
        Image with bounding box and text
    """
    try:
        x1, y1, x2, y2 = map(int, bbox)
        
        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Create text background
        text = f"{plate_text} ({confidence:.2f})"
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        
        # Draw text background rectangle
        cv2.rectangle(image, (x1, y1 - text_height - 10), 
                     (x1 + text_width, y1), (0, 255, 0), -1)
        
        # Draw text
        cv2.putText(image, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 0, 0), 2)
        
        return image
        
    except Exception as e:
        print(f"Error drawing detection box: {e}")
        return image

def resize_with_aspect_ratio(image, width=None, height=None):
    """
    Resize image while maintaining aspect ratio
    """
    try:
        (h, w) = image.shape[:2]
        
        if width is None and height is None:
            return image
        
        if width is None:
            ratio = height / float(h)
            dim = (int(w * ratio), height)
        else:
            ratio = width / float(w)
            dim = (width, int(h * ratio))
        
        resized = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
        return resized
        
    except Exception as e:
        print(f"Error resizing image: {e}")
        return image

def validate_image_file(file_path):
    """
    Validate if the file is a valid image
    """
    try:
        # Check file extension
        valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        if not any(file_path.lower().endswith(ext) for ext in valid_extensions):
            return False
        
        # Try to read the image
        image = cv2.imread(file_path)
        if image is None:
            return False
        
        # Check image dimensions
        if image.shape[0] < 50 or image.shape[1] < 50:
            return False
        
        return True
        
    except Exception as e:
        print(f"Error validating image file: {e}")
        return False
