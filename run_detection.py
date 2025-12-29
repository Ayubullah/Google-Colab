"""
Simple script to run the car and license plate detection system.
Opens camera and starts detection.
"""

import sys
import os

# Check if model exists
model_path = "runs/detect/car_plate_detection/weights/best.pt"
if not os.path.exists(model_path):
    print("=" * 60)
    print("ERROR: Model not found!")
    print("=" * 60)
    print(f"Model path: {model_path}")
    print("\nPlease train the model first:")
    print("  python train_yolo.py --model n --epochs 6 --batch 16")
    sys.exit(1)

print("=" * 60)
print("Starting Car and License Plate Detection System")
print("=" * 60)
print(f"Model: {model_path}")
print("Camera: Default (0)")
print("Confidence: 0.3")
print("\nControls:")
print("  - Press 'q' to quit")
print("  - Press 's' to save current frame")
print("=" * 60)
print("\nStarting detection...\n")

# Import and run the detector
from detect_car_plate import CarPlateDetector

# Initialize detector
detector = CarPlateDetector(
    model_path=model_path,
    confidence_threshold=0.3,
    save_dir="detected_cars",
    use_car_detection=True
)

# Run camera detection
detector.run_camera(camera_index=0, display=True)

