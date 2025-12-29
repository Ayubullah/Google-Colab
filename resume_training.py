"""
Resume training from a checkpoint.
"""

from ultralytics import YOLO

def resume_training(checkpoint_path="runs/detect/car_plate_detection/weights/last.pt",
                   data_yaml="yolo_dataset/dataset.yaml",
                   epochs=50,
                   resume=True):
    """Resume training from checkpoint."""
    print("=" * 60)
    print("Resuming YOLO Training from Checkpoint")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Dataset: {data_yaml}")
    print(f"Epochs: {epochs}")
    print("=" * 60)
    
    # Load model from checkpoint
    model = YOLO(checkpoint_path)
    
    # Resume training
    print("\nResuming training...")
    try:
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            resume=resume,
            project="runs/detect",
            name="car_plate_detection",
            save=True,
            plots=True,
            verbose=True
        )
        
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)
        print(f"\nBest model: runs/detect/car_plate_detection/weights/best.pt")
        print(f"Last model: runs/detect/car_plate_detection/weights/last.pt")
        
        return model
        
    except Exception as e:
        print(f"\nError during training: {e}")
        return None

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Resume YOLO training from checkpoint")
    parser.add_argument("--checkpoint", type=str, 
                       default="runs/detect/car_plate_detection/weights/last.pt",
                       help="Path to checkpoint")
    parser.add_argument("--data", type=str, default="yolo_dataset/dataset.yaml",
                       help="Path to dataset.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Total epochs")
    
    args = parser.parse_args()
    
    resume_training(
        checkpoint_path=args.checkpoint,
        data_yaml=args.data,
        epochs=args.epochs
    )

