"""
Script to prepare dataset for YOLO training.
Organizes images and creates annotation files.
"""

import os
import shutil
import cv2
import random
from pathlib import Path

def create_yolo_structure(base_dir="yolo_dataset"):
    """Create YOLO dataset directory structure."""
    dirs = [
        f"{base_dir}/images/train",
        f"{base_dir}/images/val",
        f"{base_dir}/labels/train",
        f"{base_dir}/labels/val"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created directory: {dir_path}")

def convert_to_yolo_format(bbox, img_width, img_height):
    """Convert bounding box from (x1, y1, x2, y2) to YOLO format (x_center, y_center, width, height) normalized."""
    x1, y1, x2, y2 = bbox
    
    x_center = ((x1 + x2) / 2) / img_width
    y_center = ((y1 + y2) / 2) / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    return x_center, y_center, width, height

def detect_car_and_plate(image_path):
    """
    Simple detection using OpenCV Haar Cascades or return full image as bounding box.
    For production, you should use pre-annotated data or a labeling tool.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None, None
    
    h, w = img.shape[:2]
    
    # For demo purposes, we'll use the full image as car bbox
    # In production, use proper annotation tools like LabelImg
    car_bbox = (0, 0, w, h)  # Full image
    
    # For plate, try to detect using cascade or use a region
    # This is a placeholder - use proper annotations in production
    plate_bbox = (w * 0.3, h * 0.7, w * 0.7, h * 0.95)  # Bottom center region
    
    return car_bbox, plate_bbox

def prepare_car_images(source_dir="dataset/car", output_base="yolo_dataset", train_split=0.8):
    """Prepare car images for YOLO training."""
    if not os.path.exists(source_dir):
        print(f"Source directory {source_dir} not found. Skipping car images.")
        return 0
    
    images = [f for f in os.listdir(source_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)
    
    train_count = int(len(images) * train_split)
    train_images = images[:train_count]
    val_images = images[train_count:]
    
    count = 0
    
    # Process training images
    for img_file in train_images:
        src_path = os.path.join(source_dir, img_file)
        dst_img = os.path.join(output_base, "images/train", f"car_{count:04d}.jpg")
        dst_label = os.path.join(output_base, "labels/train", f"car_{count:04d}.txt")
        
        img = cv2.imread(src_path)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        shutil.copy(src_path, dst_img)
        
        # Car class = 0, full image bbox
        car_bbox = convert_to_yolo_format((0, 0, w, h), w, h)
        with open(dst_label, 'w') as f:
            f.write(f"0 {car_bbox[0]:.6f} {car_bbox[1]:.6f} {car_bbox[2]:.6f} {car_bbox[3]:.6f}\n")
        
        count += 1
    
    # Process validation images
    val_count = 0
    for img_file in val_images:
        src_path = os.path.join(source_dir, img_file)
        dst_img = os.path.join(output_base, "images/val", f"car_{val_count:04d}.jpg")
        dst_label = os.path.join(output_base, "labels/val", f"car_{val_count:04d}.txt")
        
        img = cv2.imread(src_path)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        shutil.copy(src_path, dst_img)
        
        car_bbox = convert_to_yolo_format((0, 0, w, h), w, h)
        with open(dst_label, 'w') as f:
            f.write(f"0 {car_bbox[0]:.6f} {car_bbox[1]:.6f} {car_bbox[2]:.6f} {car_bbox[3]:.6f}\n")
        
        val_count += 1
    
    print(f"Prepared {count} training and {val_count} validation car images")
    return count + val_count

def prepare_plate_images(source_dir="dataset/license_plate", output_base="yolo_dataset", train_split=0.8):
    """Prepare license plate images for YOLO training."""
    if not os.path.exists(source_dir):
        print(f"Source directory {source_dir} not found. Skipping plate images.")
        return 0
    
    images = [f for f in os.listdir(source_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)
    
    train_count = int(len(images) * train_split)
    train_images = images[:train_count]
    val_images = images[train_count:]
    
    count = 0
    
    # Process training images
    for img_file in train_images:
        src_path = os.path.join(source_dir, img_file)
        dst_img = os.path.join(output_base, "images/train", f"plate_{count:04d}.jpg")
        dst_label = os.path.join(output_base, "labels/train", f"plate_{count:04d}.txt")
        
        img = cv2.imread(src_path)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        shutil.copy(src_path, dst_img)
        
        # License plate class = 1, full image bbox
        plate_bbox = convert_to_yolo_format((0, 0, w, h), w, h)
        with open(dst_label, 'w') as f:
            f.write(f"1 {plate_bbox[0]:.6f} {plate_bbox[1]:.6f} {plate_bbox[2]:.6f} {plate_bbox[3]:.6f}\n")
        
        count += 1
    
    # Process validation images
    val_count = 0
    for img_file in val_images:
        src_path = os.path.join(source_dir, img_file)
        dst_img = os.path.join(output_base, "images/val", f"plate_{val_count:04d}.jpg")
        dst_label = os.path.join(output_base, "labels/val", f"plate_{val_count:04d}.txt")
        
        img = cv2.imread(src_path)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        shutil.copy(src_path, dst_img)
        
        plate_bbox = convert_to_yolo_format((0, 0, w, h), w, h)
        with open(dst_label, 'w') as f:
            f.write(f"1 {plate_bbox[0]:.6f} {plate_bbox[1]:.6f} {plate_bbox[2]:.6f} {plate_bbox[3]:.6f}\n")
        
        val_count += 1
    
    print(f"Prepared {count} training and {val_count} validation plate images")
    return count + val_count

def create_dataset_yaml(output_path="yolo_dataset/dataset.yaml", base_path=None):
    """Create dataset.yaml file for YOLO training."""
    if base_path is None:
        base_path = os.path.abspath("yolo_dataset")
    
    yaml_content = f"""# Car and License Plate Detection Dataset
path: {base_path}
train: images/train
val: images/val

# Classes
names:
  0: car
  1: license_plate

nc: 2
"""
    
    with open(output_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"Created dataset.yaml at {output_path}")

if __name__ == "__main__":
    print("=" * 50)
    print("Preparing YOLO Dataset")
    print("=" * 50)
    
    # Create directory structure
    create_yolo_structure()
    
    # Prepare car images
    car_count = prepare_car_images()
    
    # Prepare plate images
    plate_count = prepare_plate_images()
    
    # Create dataset.yaml
    base_path = os.path.abspath("yolo_dataset").replace('\\', '/')
    create_dataset_yaml(base_path=base_path)
    
    print("\n" + "=" * 50)
    print("Dataset preparation complete!")
    print(f"Total images prepared: {car_count + plate_count}")
    print("=" * 50)
    print("\nNext step: Run train_yolo.py to train the YOLO model.")
    print("\nNote: For better results, manually annotate images using LabelImg tool:")
    print("  - Install: pip install labelImg")
    print("  - Run: labelImg")
    print("  - Set format to YOLO")

