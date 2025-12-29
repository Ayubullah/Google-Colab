"""
Quick start script to run the complete pipeline:
1. Download images
2. Prepare dataset
3. Train model
4. Run detection

Run with: python run_pipeline.py
"""

import os
import sys
import subprocess

def run_step(step_name, script_name, description):
    """Run a pipeline step."""
    print("\n" + "=" * 60)
    print(f"STEP: {step_name}")
    print(f"Description: {description}")
    print("=" * 60)
    
    response = input(f"\nRun {script_name}? (y/n): ").strip().lower()
    if response == 'y':
        try:
            subprocess.run([sys.executable, script_name], check=True)
            print(f"\n✓ {step_name} completed successfully!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n✗ {step_name} failed with error: {e}")
            return False
        except KeyboardInterrupt:
            print(f"\n✗ {step_name} interrupted by user")
            return False
    else:
        print(f"Skipping {step_name}...")
        return None

def main():
    print("=" * 60)
    print("Car and License Plate Recognition - Complete Pipeline")
    print("=" * 60)
    print("\nThis script will guide you through:")
    print("1. Downloading car and license plate images")
    print("2. Preparing the dataset for YOLO training")
    print("3. Training the YOLO model")
    print("4. Running real-time detection")
    print("\nYou can skip any step if you've already completed it.")
    
    # Step 1: Download images
    run_step(
        "1. Download Images",
        "download_images.py",
        "Download car and license plate images from the web"
    )
    
    # Step 2: Prepare dataset
    run_step(
        "2. Prepare Dataset",
        "prepare_dataset.py",
        "Organize images into YOLO format with annotations"
    )
    
    # Step 3: Train model
    print("\n" + "=" * 60)
    print("STEP: 3. Train YOLO Model")
    print("Description: Train YOLO model for car and plate detection")
    print("=" * 60)
    
    train_response = input("\nTrain YOLO model? (y/n): ").strip().lower()
    if train_response == 'y':
        print("\nTraining options:")
        print("  - Model size: n (nano), s (small), m (medium), l (large), x (xlarge)")
        print("  - Epochs: Number of training iterations (recommended: 100-200)")
        print("  - Batch size: Images per batch (adjust based on GPU memory)")
        
        model_size = input("Model size [n]: ").strip() or "n"
        epochs = input("Epochs [100]: ").strip() or "100"
        batch = input("Batch size [16]: ").strip() or "16"
        
        try:
            cmd = [
                sys.executable, "train_yolo.py",
                "--model", model_size,
                "--epochs", epochs,
                "--batch", batch
            ]
            subprocess.run(cmd, check=True)
            print("\n✓ Model training completed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Training failed with error: {e}")
        except KeyboardInterrupt:
            print("\n✗ Training interrupted by user")
    
    # Step 4: Run detection
    print("\n" + "=" * 60)
    print("STEP: 4. Run Detection")
    print("Description: Real-time car and license plate detection from camera")
    print("=" * 60)
    
    detect_response = input("\nRun detection? (y/n): ").strip().lower()
    if detect_response == 'y':
        model_path = input("Model path [runs/detect/car_plate_detection/weights/best.pt]: ").strip()
        if not model_path:
            model_path = "runs/detect/car_plate_detection/weights/best.pt"
        
        camera = input("Camera index [0]: ").strip() or "0"
        confidence = input("Confidence threshold [0.5]: ").strip() or "0.5"
        
        try:
            cmd = [
                sys.executable, "detect_car_plate.py",
                "--model", model_path,
                "--camera", camera,
                "--confidence", confidence
            ]
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Detection failed with error: {e}")
        except KeyboardInterrupt:
            print("\n✓ Detection stopped by user")
    
    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)
    print("\nCheck the 'detected_cars' directory for saved detection results.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user. Exiting...")
        sys.exit(0)

