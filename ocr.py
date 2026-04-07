import cv2
import numpy as np
import easyocr
import re

class OCRProcessor:
    def __init__(self):
        """Initialize the EasyOCR reader"""
        try:
            # Initialize EasyOCR reader for English and numbers
            self.reader = easyocr.Reader(['en'], gpu=False)
            print("EasyOCR initialized successfully")
        except Exception as e:
            print(f"Error initializing EasyOCR: {e}")
            self.reader = None
    
    def extract_text(self, plate_image):
        """
        Extract text from license plate image with enhanced accuracy
        """
        try:
            if self.reader is None:
                return "", 0.0
            
            print("Starting enhanced OCR extraction...")
            
            # Try multiple preprocessing methods for best accuracy
            preprocessing_methods = [
                ("Standard", self._preprocess_plate),
                ("High-Accuracy", self._preprocess_plate_high_accuracy),
                ("Alternative", self._preprocess_plate_alternative),
                ("Edge Enhanced", self._preprocess_plate_edge_enhancement),
                ("Original", lambda img: img)
            ]
            
            all_results = []
            
            for method_name, method in preprocessing_methods:
                try:
                    print(f"Trying {method_name} preprocessing...")
                    processed = method(plate_image)
                    results = self.reader.readtext(processed)
                    
                    method_results = []
                    for (bbox, text, confidence) in results:
                        if confidence > 0.3:  # Lower threshold for initial detection
                            cleaned_text = self._clean_plate_text(text)
                            if cleaned_text:
                                method_results.append((cleaned_text, confidence))
                                print(f"  {method_name}: '{cleaned_text}' - Confidence: {confidence:.3f}")
                    
                    if method_results:
                        # Combine all texts from this method
                        combined_text = "".join([text for text, conf in method_results])
                        avg_confidence = sum(conf for text, conf in method_results) / len(method_results)
                        all_results.append((combined_text, avg_confidence, method_name))
                
                except Exception as e:
                    print(f"Error in {method_name} preprocessing: {e}")
                    continue
            
            # Select the best result
            if all_results:
                # Sort by confidence first, then by method priority
                method_priority = {"High-Accuracy": 5, "Standard": 4, "Alternative": 3, "Edge Enhanced": 2, "Original": 1}
                all_results.sort(key=lambda x: (x[1], method_priority.get(x[2], 0)), reverse=True)
                
                best_text, best_confidence, best_method = all_results[0]
                print(f"Best result: '{best_text}' - Confidence: {best_confidence:.3f} (Method: {best_method})")
                return best_text, best_confidence
            
            # If all methods fail, try the comprehensive multiple attempts
            print("All standard methods failed, trying comprehensive multiple attempts...")
            return self.extract_text_multiple_attempts(plate_image)
            
        except Exception as e:
            print(f"Error in OCR processing: {e}")
            return "", 0.0
    
    def _preprocess_plate(self, plate_image):
        """
        Preprocess license plate image for OCR with enhanced accuracy
        """
        try:
            # Convert to grayscale
            if len(plate_image.shape) == 3:
                gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = plate_image
            
            # Resize to make text more readable - larger size for better OCR
            height, width = gray.shape
            target_height = 100  # Increased from 80
            if height < target_height:
                scale_factor = target_height / height
                new_width = int(width * scale_factor)
                gray = cv2.resize(gray, (new_width, target_height), interpolation=cv2.INTER_CUBIC)
            
            # Apply CLAHE for better contrast
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)
            
            # Denoise with bilateral filter (preserves edges better)
            denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            # Apply adaptive threshold for better text extraction
            binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY, 11, 2)
            
            # Morphological operations to clean up text
            kernel = np.ones((2, 2), np.uint8)
            cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            # Remove small noise
            kernel2 = np.ones((1, 1), np.uint8)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel2)
            
            return cleaned
            
        except Exception as e:
            print(f"Error in plate preprocessing: {e}")
            return plate_image
    
    def _preprocess_plate_alternative(self, plate_image):
        """
        Alternative preprocessing method
        """
        try:
            # Convert to grayscale
            if len(plate_image.shape) == 3:
                gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = plate_image
            
            # Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Adaptive threshold
            binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY, 11, 2)
            
            # Invert if needed (EasyOCR works better with dark text on light background)
            mean_val = np.mean(binary)
            if mean_val > 127:
                binary = cv2.bitwise_not(binary)
            
            return binary
            
        except Exception as e:
            print(f"Error in alternative preprocessing: {e}")
            return plate_image
    
    def _clean_plate_text(self, text):
        """
        Clean and validate the extracted license plate text with character correction
        """
        try:
            # Remove unwanted characters and spaces
            cleaned = re.sub(r'[^A-Za-z0-9]', '', text)
            
            # Convert to uppercase
            cleaned = cleaned.upper()
            
            # Common OCR corrections
            corrections = {
                '0': 'O',  # Zero to O (in letter positions)
                '1': 'I',  # One to I
                '2': 'Z',  # Two to Z
                '5': 'S',  # Five to S
                '8': 'B',  # Eight to B
            }
            
            # Apply corrections based on context (simplified)
            if len(cleaned) >= 2:
                # If first character is a number, it's likely a letter
                if cleaned[0] in '01258':
                    cleaned = corrections.get(cleaned[0], cleaned[0]) + cleaned[1:]
                
                # Common patterns for license plates
                if len(cleaned) >= 4:
                    # Pattern like ABC123 (letters first, then numbers)
                    if re.match(r'^[A-Z]{2,4}[0-9]{1,4}$', cleaned):
                        return cleaned
                    
                    # Pattern like 123ABC (numbers first, then letters)
                    if re.match(r'^[0-9]{1,4}[A-Z]{2,4}$', cleaned):
                        return cleaned
            
            # Very flexible validation - accept almost any alphanumeric text
            if len(cleaned) < 1 or len(cleaned) > 15:
                return ""
            
            # If it's a reasonable length, accept it
            if 2 <= len(cleaned) <= 10:
                return cleaned
            
            # For longer text, try to extract meaningful patterns
            patterns = [
                r'[A-Z]{2}[0-9]{2}[A-Z]{0,2}[0-9]{1,4}',  # Indian format
                r'[A-Z]{3}[0-9]{1,4}',  # Format like ABC123
                r'[A-Z]{2}[0-9]{1,4}',  # Format like AB123
                r'[0-9]{3}[A-Z]{3}',  # Format like 123ABC
                r'[A-Z]{1,4}[0-9]{1,4}',  # Mixed format
                r'[0-9]{1,4}[A-Z]{1,4}',  # Mixed format reversed
            ]
            
            for pattern in patterns:
                match = re.search(pattern, cleaned)
                if match:
                    return match.group(0)
            
            # Extract alphanumeric sequences
            alnum_sequences = re.findall(r'[A-Z0-9]{2,}', cleaned)
            if alnum_sequences:
                # Return the longest reasonable sequence
                for seq in alnum_sequences:
                    if 2 <= len(seq) <= 8:
                        return seq
            
            # Last resort: return first 6 characters if reasonable
            if len(cleaned) >= 2:
                return cleaned[:6]
            
            return ""
            
        except Exception as e:
            print(f"Error cleaning plate text: {e}")
            return text.upper() if text else ""
    
    def extract_text_multiple_attempts(self, plate_image):
        """
        Extract text with multiple preprocessing attempts for maximum accuracy
        """
        preprocessing_methods = [
            self._preprocess_plate,                    # Standard preprocessing
            self._preprocess_plate_high_accuracy,      # High-accuracy method
            self._preprocess_plate_alternative,        # Alternative method
            self._preprocess_plate_edge_enhancement,   # Edge enhancement
            lambda img: img,                           # Original image (no preprocessing)
        ]
        
        best_result = ("", 0.0)
        all_results = []
        
        for i, method in enumerate(preprocessing_methods):
            try:
                print(f"Trying preprocessing method {i+1}...")
                processed = method(plate_image)
                results = self.reader.readtext(processed)
                
                method_results = []
                for (bbox, text, confidence) in results:
                    cleaned_text = self._clean_plate_text(text)
                    if cleaned_text and confidence > 0.5:  # Higher confidence threshold
                        method_results.append((cleaned_text, confidence))
                        print(f"  Method {i+1} result: '{cleaned_text}' - Confidence: {confidence:.3f}")
                
                if method_results:
                    # Combine all texts from this method
                    combined_text = "".join([text for text, conf in method_results])
                    avg_confidence = sum(conf for text, conf in method_results) / len(method_results)
                    all_results.append((combined_text, avg_confidence))
                    
                    if avg_confidence > best_result[1]:
                        best_result = (combined_text, avg_confidence)
            
            except Exception as e:
                print(f"Error in preprocessing method {i+1}: {e}")
                continue
        
        # If we have multiple results, try to find the best one
        if all_results:
            # Sort by confidence and take the best
            all_results.sort(key=lambda x: x[1], reverse=True)
            print(f"Best result: '{all_results[0][0]}' - Confidence: {all_results[0][1]:.3f}")
            return all_results[0]
        
        return best_result
    
    def _preprocess_plate_edge_enhancement(self, plate_image):
        """
        Edge enhancement preprocessing
        """
        try:
            if len(plate_image.shape) == 3:
                gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = plate_image
            
            # Apply Laplacian filter for edge enhancement
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            enhanced = cv2.convertScaleAbs(laplacian)
            
            # Combine with original
            combined = cv2.addWeighted(gray, 0.7, enhanced, 0.3, 0)
            
            return combined
            
        except Exception as e:
            print(f"Error in edge enhancement: {e}")
            return plate_image
    
    def _preprocess_plate_high_accuracy(self, plate_image):
        """
        High-accuracy preprocessing method for better character recognition
        """
        try:
            # Convert to grayscale
            if len(plate_image.shape) == 3:
                gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = plate_image
            
            # Resize to larger size for better OCR
            height, width = gray.shape
            target_height = 120  # Even larger for maximum accuracy
            if height < target_height:
                scale_factor = target_height / height
                new_width = int(width * scale_factor)
                gray = cv2.resize(gray, (new_width, target_height), interpolation=cv2.INTER_LANCZOS4)
            
            # Apply multiple enhancement techniques
            
            # 1. CLAHE for contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced1 = clahe.apply(gray)
            
            # 2. Gamma correction for brightness adjustment
            gamma = 1.2
            enhanced2 = np.array(255 * (enhanced1 / 255) ** gamma, dtype='uint8')
            
            # 3. Sharpening filter
            kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(enhanced2, -1, kernel_sharpen)
            
            # 4. Bilateral filter for noise reduction while preserving edges
            denoised = cv2.bilateralFilter(sharpened, 5, 50, 50)
            
            # 5. Multiple thresholding approaches
            # Otsu thresholding
            _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Adaptive thresholding
            adaptive = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                            cv2.THRESH_BINARY, 11, 2)
            
            # Combine the best of both methods
            combined = cv2.bitwise_or(otsu, adaptive)
            
            # 6. Morphological operations for text cleanup
            kernel = np.ones((2, 2), np.uint8)
            cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
            
            # 7. Final noise removal
            kernel_small = np.ones((1, 1), np.uint8)
            final = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_small)
            
            return final
            
        except Exception as e:
            print(f"Error in high-accuracy preprocessing: {e}")
            return plate_image
