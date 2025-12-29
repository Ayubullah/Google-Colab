"""
Script to train YOLO model for car and license plate detection.
Uses Ultralytics YOLOv8 for training.
"""

import os
from ultralytics import YOLO
import torch

def train_yolo_model(
    data_yaml="yolo_dataset/dataset.yaml",
    model_size="n",  # n=nano, s=small, m=medium, l=large, x=xlarge
    epochs=100,
    imgsz=640,
    batch=16,
    device=None
):
    """
    Train YOLO model for car and license plate detection.
    
    Args:
        data_yaml: Path to dataset.yaml file
        model_size: YOLO model size (n, s, m, l, x)
        epochs: Number of training epochs
        imgsz: Image size for training
        batch: Batch size
        device: Device to use (None for auto, 'cpu', 'cuda', or '0', '1', etc.)
    """
    
    if not os.path.exists(data_yaml):
        print(f"Error: Dataset YAML file not found at {data_yaml}")
        print("Please run prepare_dataset.py first to create the dataset.")
        return None
    
    # Check if CUDA is available
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 50)
    print("YOLO Model Training")
    print("=" * 50)
    print(f"Dataset: {data_yaml}")
    print(f"Model: YOLOv8{model_size}")
    print(f"Epochs: {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch size: {batch}")
    print(f"Device: {device}")
    print("=" * 50)
    
    # Initialize YOLO model
    model_name = f"yolov8{model_size}.pt"
    print(f"\nLoading model: {model_name}")
    model = YOLO(model_name)
    
    # Train the model
    print("\nStarting training...")
    try:
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project="runs/detect",
            name="car_plate_detection",
            save=True,
            plots=True,
            verbose=True
        )
        
        print("\n" + "=" * 50)
        print("Training completed successfully!")
        print("=" * 50)
        print(f"\nBest model saved at: runs/detect/car_plate_detection/weights/best.pt")
        print(f"Last model saved at: runs/detect/car_plate_detection/weights/last.pt")
        
        return model
        
    except Exception as e:
        print(f"\nError during training: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have enough images in the dataset")
        print("2. Check that dataset.yaml paths are correct")
        print("3. Verify image and label files are properly formatted")
        print("4. Ensure you have sufficient GPU memory (or use smaller batch size)")
        return None

def validate_model(model_path, data_yaml="yolo_dataset/dataset.yaml"):
    """Validate a trained model."""
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return None
    
    model = YOLO(model_path)
    results = model.val(data=data_yaml)
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train YOLO model for car and license plate detection")
    parser.add_argument("--data", type=str, default="yolo_dataset/dataset.yaml", help="Path to dataset.yaml")
    parser.add_argument("--model", type=str, default="n", choices=['n', 's', 'm', 'l', 'x'], help="Model size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, or auto)")
    
    args = parser.parse_args()
    
    # Train the model
    model = train_yolo_model(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device
    )
    
    if model:
        print("\nTraining summary:")
        print("- Check the training plots in runs/detect/car_plate_detection/")
        print("- Use the best.pt model for inference")
        print("- Run detect_car_plate.py to test the model")

