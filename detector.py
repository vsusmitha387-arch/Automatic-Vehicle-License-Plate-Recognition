import cv2
import numpy as np
from ultralytics import YOLO
import os

class LicensePlateDetector:
    def __init__(self):
        """Initialize the YOLO model for license plate detection"""
        try:
            # Try to load a pre-trained YOLOv8 model
            # First attempt: use YOLOv8n (nano) model for faster inference
            self.model = YOLO('yolov8n.pt')
            
            # If specific license plate model is available, use it
            # For demo purposes, we'll use a general object detection model
            # In production, you would use a fine-tuned license plate detection model
            print("YOLO model loaded successfully")
            
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("Downloading YOLOv8n model...")
            self.model = YOLO('yolov8n.pt')  # This will download the model
        
        self.confidence_threshold = 0.25  # Even lower threshold for better detection
        self.target_classes = [0, 2, 3, 5, 7]  # person, car, motorcycle, bus, truck
        
    def detect(self, image):
        """
        Detect license plates in the input image
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            List of detected license plates with bounding boxes and confidence scores
            Format: [(x1, y1, x2, y2, confidence), ...]
        """
        try:
            # Run YOLO inference
            results = self.model(image, conf=self.confidence_threshold)
            
            detected_plates = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Filter for relevant vehicle classes
                        if class_id in self.target_classes:
                            # Expand bounding box to potentially include license plate
                            expanded_box = self._expand_bbox_for_plate(x1, y1, x2, y2, image.shape)
                            detected_plates.append((*expanded_box, float(confidence)))
            
            # Always try direct license plate detection as well
            direct_plates = self._detect_license_plates_directly(image)
            detected_plates.extend(direct_plates)
            
            # Remove duplicates (plates with very similar coordinates)
            detected_plates = self._remove_duplicate_plates(detected_plates)
            
            # Sort by confidence
            detected_plates.sort(key=lambda x: x[4], reverse=True)
            
            return detected_plates
            
        except Exception as e:
            print(f"Error in license plate detection: {e}")
            return []
    
    def _expand_bbox_for_plate(self, x1, y1, x2, y2, image_shape):
        """
        Expand the bounding box to include potential license plate area
        License plates are typically at the bottom of vehicles
        """
        height, width = image_shape[:2]
        
        # Expand bottom area more (license plates are usually at the bottom)
        expand_y = int((y2 - y1) * 0.3)
        expand_x = int((x2 - x1) * 0.1)
        
        # Focus on lower portion of the vehicle
        new_y1 = max(0, int(y1 + (y2 - y1) * 0.6))
        new_y2 = min(height, int(y2 + expand_y))
        new_x1 = max(0, int(x1 - expand_x))
        new_x2 = min(width, int(x2 + expand_x))
        
        return new_x1, new_y1, new_x2, new_y2
    
    def _detect_license_plates_directly(self, image):
        """
        Fallback method: detect license plates using traditional computer vision
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply bilateral filter to reduce noise while preserving edges
            filtered = cv2.bilateralFilter(gray, 11, 17, 17)
            
            # Apply edge detection
            edged = cv2.Canny(filtered, 30, 200)
            
            # Find contours
            contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            
            detected_plates = []
            
            # Sort contours by area (largest first)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            
            for contour in contours[:20]:  # Check top 20 largest contours
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check aspect ratio (license plates are typically rectangular)
                aspect_ratio = w / h
                
                # More flexible aspect ratio range (1.2:1 to 8:1) and smaller minimum size
                if 1.2 <= aspect_ratio <= 8.0 and w > 40 and h > 10:
                    # Check if the area is reasonable
                    area = cv2.contourArea(contour)
                    if area > 200:  # Even lower minimum area threshold
                        # Additional check: verify it's a rectangle-like shape
                        rect = cv2.minAreaRect(contour)
                        box = cv2.boxPoints(rect)
                        box = np.array(box, dtype=np.int32)
                        
                        # Calculate rectangularity
                        rect_area = w * h
                        rectangularity = area / rect_area if rect_area > 0 else 0
                        
                        if rectangularity > 0.4:  # At least 40% rectangular
                            detected_plates.append((x, y, x + w, y + h, 0.6))
            
            # Also try using morphological operations for better detection
            if not detected_plates:
                detected_plates = self._detect_with_morphology(gray)
            
            return detected_plates[:5]  # Return top 5 potential plates
            
        except Exception as e:
            print(f"Error in direct license plate detection: {e}")
            return []
    
    def _remove_duplicate_plates(self, plates):
        """
        Remove duplicate license plate detections based on overlapping bounding boxes
        """
        try:
            if not plates:
                return []
            
            unique_plates = []
            for plate in plates:
                x1, y1, x2, y2, conf = plate
                is_duplicate = False
                
                for unique_plate in unique_plates:
                    ux1, uy1, ux2, uy2, _ = unique_plate
                    
                    # Calculate intersection over union (IoU)
                    intersection_x1 = max(x1, ux1)
                    intersection_y1 = max(y1, uy1)
                    intersection_x2 = min(x2, ux2)
                    intersection_y2 = min(y2, uy2)
                    
                    if intersection_x1 < intersection_x2 and intersection_y1 < intersection_y2:
                        intersection_area = (intersection_x2 - intersection_x1) * (intersection_y2 - intersection_y1)
                        plate_area = (x2 - x1) * (y2 - y1)
                        unique_plate_area = (ux2 - ux1) * (uy2 - uy1)
                        union_area = plate_area + unique_plate_area - intersection_area
                        
                        iou = intersection_area / union_area if union_area > 0 else 0
                        
                        if iou > 0.3:  # 30% overlap threshold
                            is_duplicate = True
                            break
                
                if not is_duplicate:
                    unique_plates.append(plate)
            
            return unique_plates
            
        except Exception as e:
            print(f"Error removing duplicate plates: {e}")
            return plates
    
    def _detect_with_morphology(self, gray):
        """
        Alternative detection using morphological operations
        """
        try:
            # Apply adaptive threshold
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY, 11, 2)
            
            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            detected_plates = []
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                if 1.2 <= aspect_ratio <= 8.0 and w > 40 and h > 10:
                    area = cv2.contourArea(contour)
                    if area > 200:
                        detected_plates.append((x, y, x + w, y + h, 0.5))
            
            return detected_plates[:3]
            
        except Exception as e:
            print(f"Error in morphological detection: {e}")
            return []
    
    def preprocess_for_detection(self, image):
        """
        Preprocess image to improve detection accuracy
        """
        try:
            # Increase contrast
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            # Denoise
            denoised = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
            
            return denoised
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return image
