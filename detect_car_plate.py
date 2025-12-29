"""
Main detection script for real-time car and license plate detection with OCR.
Detects cars, extracts license plates, reads plate numbers, and saves images.
"""

import cv2
import os
from datetime import datetime
from ultralytics import YOLO
import easyocr
import numpy as np
from pathlib import Path

class CarPlateDetector:
    def __init__(self, model_path="runs/detect/car_plate_detection/weights/best.pt", 
                 confidence_threshold=0.5, save_dir="detected_cars", use_car_detection=True):
        """
        Initialize the car and license plate detector.
        
        Args:
            model_path: Path to trained YOLO model for plate detection
            confidence_threshold: Minimum confidence for detections
            save_dir: Directory to save detected images
            use_car_detection: Use pre-trained model for car detection first
        """
        self.confidence_threshold = confidence_threshold
        self.save_dir = save_dir
        self.use_car_detection = use_car_detection
        os.makedirs(save_dir, exist_ok=True)
        
        # Load plate detection model
        print(f"Loading plate detection model from {model_path}...")
        if os.path.exists(model_path):
            self.plate_model = YOLO(model_path)
            print("Custom plate detection model loaded!")
        else:
            print(f"Warning: Model not found at {model_path}")
            print("Using pre-trained YOLOv8 model as fallback...")
            self.plate_model = YOLO("yolov8n.pt")
        
        # Load car detection model (pre-trained COCO model)
        if use_car_detection:
            print("Loading pre-trained car detection model...")
            self.car_model = YOLO("yolov8n.pt")  # COCO pre-trained (includes 'car' class)
            print("Car detection model loaded!")
        else:
            self.car_model = None
        
        # Initialize OCR reader
        print("Initializing OCR reader...")
        try:
            self.reader = easyocr.Reader(['en'], gpu=True)  # Use GPU if available
        except:
            self.reader = easyocr.Reader(['en'], gpu=False)  # Fallback to CPU
            print("Using CPU for OCR")
        
        # Class names
        self.class_names = {0: 'car', 1: 'license_plate'}
        # COCO class 2 is 'car'
        self.coco_car_class = 2
        
        print("Detection system ready!")
    
    def detect_objects(self, frame):
        """Detect cars and license plates in the frame."""
        # First detect cars if enabled
        cars = []
        if self.use_car_detection and self.car_model:
            car_results = self.car_model(frame, conf=0.25, classes=[self.coco_car_class], verbose=False)
            for result in car_results:
                for box in result.boxes:
                    if int(box.cls[0]) == self.coco_car_class:
                        cars.append(box)
        
        # Detect license plates
        plate_results = self.plate_model(frame, conf=self.confidence_threshold, verbose=False)
        
        # Combine results - for now, return plate results and cars separately
        # We'll modify process_frame to handle both
        return plate_results[0], cars
    
    def extract_plate_region(self, frame, plate_bbox):
        """Extract license plate region from frame."""
        x1, y1, x2, y2 = plate_bbox
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # Ensure coordinates are within frame bounds
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        if x2 > x1 and y2 > y1:
            plate_roi = frame[y1:y2, x1:x2]
            return plate_roi
        return None
    
    def preprocess_plate_image(self, plate_image):
        """Preprocess plate image for better OCR results."""
        # Convert to grayscale
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image
        
        # Resize if too small
        h, w = gray.shape
        if h < 30 or w < 100:
            scale = max(30/h, 100/w) * 1.5
            new_w, new_h = int(w * scale), int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Apply thresholding
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(thresh, None, 10, 7, 21)
        
        return denoised
    
    def read_plate_number(self, plate_image):
        """Read license plate number using OCR."""
        if plate_image is None or plate_image.size == 0:
            return None
        
        try:
            # Preprocess the image
            processed = self.preprocess_plate_image(plate_image)
            
            # Perform OCR
            results = self.reader.readtext(processed)
            
            if results:
                # Combine all detected text
                plate_text = ' '.join([result[1] for result in results])
                # Clean up the text (remove spaces, special chars)
                plate_text = ''.join(c for c in plate_text if c.isalnum() or c in ['-', ' '])
                return plate_text.strip()
            
            return None
        except Exception as e:
            print(f"OCR Error: {e}")
            return None
    
    def draw_detections(self, frame, detections, plate_numbers=None, cars=None):
        """Draw bounding boxes and labels on frame."""
        if plate_numbers is None:
            plate_numbers = {}
        if cars is None:
            cars = []
        
        # Draw car boxes
        for car in cars:
            x1, y1, x2, y2 = [int(c) for c in car['bbox']]
            conf = car['confidence']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"Car: {conf:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw plate boxes
        for i, box in enumerate(detections.boxes):
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Get class and confidence
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = self.class_names.get(cls, f"class_{cls}")
            
            # License plate color
            color = (255, 0, 0)  # Blue
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            label = f"{class_name}: {conf:.2f}"
            if i in plate_numbers:
                label += f" - {plate_numbers[i]}"
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def process_frame(self, frame):
        """Process a single frame: detect, extract plates, read OCR, and return results."""
        # Detect objects
        detections, car_boxes = self.detect_objects(frame)
        
        cars = []
        plates = []
        plate_numbers = {}
        
        # Process car detections
        for i, box in enumerate(car_boxes):
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox = (x1, y1, x2, y2)
            cars.append({
                'bbox': bbox,
                'confidence': conf
            })
        
        # Process plate detections
        for i, box in enumerate(detections.boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            
            if conf < self.confidence_threshold:
                continue
            
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox = (x1, y1, x2, y2)
            
            # Our model only has license_plate (class 1) or car (class 0)
            if cls == 1:  # License plate
                plates.append({
                    'bbox': bbox,
                    'confidence': conf,
                    'id': i
                })
                
                # Extract and read plate number
                plate_roi = self.extract_plate_region(frame, bbox)
                if plate_roi is not None:
                    plate_number = self.read_plate_number(plate_roi)
                    if plate_number:
                        plate_numbers[i] = plate_number
            elif cls == 0:  # Car from our custom model (if any)
                cars.append({
                    'bbox': bbox,
                    'confidence': conf
                })
        
        return cars, plates, plate_numbers, detections
    
    def save_detection(self, frame, cars, plates, plate_numbers, timestamp=None):
        """Save detected image with annotations."""
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create annotated frame
        annotated_frame = frame.copy()
        
        # Draw all detections
        for car in cars:
            x1, y1, x2, y2 = [int(c) for c in car['bbox']]
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Car: {car['confidence']:.2f}", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        for plate in plates:
            x1, y1, x2, y2 = [int(c) for c in plate['bbox']]
            plate_id = plate.get('id')
            plate_text = plate_numbers.get(plate_id, "Unknown")
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(annotated_frame, f"Plate: {plate_text}", 
                       (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # Save image
        filename = f"detection_{timestamp}.jpg"
        filepath = os.path.join(self.save_dir, filename)
        cv2.imwrite(filepath, annotated_frame)
        
        # Save plate numbers to text file
        if plate_numbers:
            txt_filename = f"detection_{timestamp}.txt"
            txt_filepath = os.path.join(self.save_dir, txt_filename)
            with open(txt_filepath, 'w') as f:
                f.write(f"Detection Time: {timestamp}\n")
                f.write(f"Cars Detected: {len(cars)}\n")
                f.write(f"Plates Detected: {len(plates)}\n\n")
                for plate_id, plate_num in plate_numbers.items():
                    f.write(f"Plate {plate_id}: {plate_num}\n")
        
        return filepath
    
    def run_camera(self, camera_index=0, display=True):
        """Run detection on camera feed."""
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return
        
        print("\nCamera started. Press 'q' to quit, 's' to save current frame.")
        print("Detection will automatically save when cars are detected.\n")
        
        frame_count = 0
        last_save_time = 0
        cars, plates, plate_numbers, detections = [], [], {}, None
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                frame_count += 1
                
                # Process every 5th frame for performance
                if frame_count % 5 == 0:
                    cars, plates, plate_numbers, detections = self.process_frame(frame)
                    
                    # Draw detections
                    annotated_frame = self.draw_detections(frame.copy(), detections, plate_numbers, cars)
                    
                    # Save if car detected (throttle saves to once per 3 seconds)
                    current_time = datetime.now().timestamp()
                    if cars and (current_time - last_save_time) > 3:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        saved_path = self.save_detection(frame, cars, plates, plate_numbers, timestamp)
                        print(f"Saved detection: {saved_path}")
                        if plate_numbers:
                            print(f"  Plate numbers: {', '.join(plate_numbers.values())}")
                        last_save_time = current_time
                    
                    if display:
                        cv2.imshow('Car and License Plate Detection', annotated_frame)
                else:
                    if display:
                        cv2.imshow('Car and License Plate Detection', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Process frame if not already processed
                    if detections is None or frame_count % 5 != 0:
                        cars, plates, plate_numbers, detections = self.process_frame(frame)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    saved_path = self.save_detection(frame, cars, plates, plate_numbers, timestamp)
                    print(f"Manually saved: {saved_path}")
        
        except KeyboardInterrupt:
            print("\nStopping detection...")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("Camera released.")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Car and License Plate Detection with OCR")
    parser.add_argument("--model", type=str, 
                       default="runs/detect/car_plate_detection/weights/best.pt",
                       help="Path to YOLO model")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--save-dir", type=str, default="detected_cars", help="Directory to save images")
    parser.add_argument("--no-display", action="store_true", help="Don't display video feed")
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = CarPlateDetector(
        model_path=args.model,
        confidence_threshold=args.confidence,
        save_dir=args.save_dir
    )
    
    # Run camera detection
    detector.run_camera(camera_index=args.camera, display=not args.no_display)

if __name__ == "__main__":
    main()

