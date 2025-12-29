"""
Convert Pascal VOC XML annotations to YOLO format.
Processes images and annotations from the images/ and annotations/ folders.
"""

import os
import xml.etree.ElementTree as ET
import cv2
import shutil
import random
from pathlib import Path

def convert_voc_to_yolo(xml_path, img_width, img_height):
    """
    Convert Pascal VOC bounding box to YOLO format.
    Returns list of (class_id, x_center, y_center, width, height) normalized.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    yolo_annotations = []
    
    for obj in root.findall('object'):
        class_name = obj.find('name').text.lower()
        
        # Map class names to YOLO class IDs
        # "licence" or "license" -> class 1 (license_plate)
        if 'licence' in class_name or 'license' in class_name or 'plate' in class_name:
            class_id = 1  # license_plate
        elif 'car' in class_name or 'vehicle' in class_name:
            class_id = 0  # car
        else:
            class_id = 1  # Default to license_plate
        
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        
        # Convert to YOLO format (normalized center x, center y, width, height)
        x_center = ((xmin + xmax) / 2.0) / img_width
        y_center = ((ymin + ymax) / 2.0) / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        
        yolo_annotations.append((class_id, x_center, y_center, width, height))
    
    return yolo_annotations

def process_images_and_annotations(images_dir="images", annotations_dir="annotations", 
                                   output_base="yolo_dataset", train_split=0.8):
    """
    Process images and XML annotations, convert to YOLO format.
    """
    # Create output directories
    train_img_dir = os.path.join(output_base, "images", "train")
    val_img_dir = os.path.join(output_base, "images", "val")
    train_label_dir = os.path.join(output_base, "labels", "train")
    val_label_dir = os.path.join(output_base, "labels", "val")
    
    for dir_path in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Get all image files
    image_files = [f for f in os.listdir(images_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
    
    # Shuffle for train/val split
    random.seed(42)
    random.shuffle(image_files)
    
    train_count = int(len(image_files) * train_split)
    train_images = image_files[:train_count]
    val_images = image_files[train_count:]
    
    print(f"Processing {len(image_files)} images...")
    print(f"  Training: {len(train_images)}")
    print(f"  Validation: {len(val_images)}")
    
    # Process training images
    train_processed = 0
    for idx, img_file in enumerate(train_images):
        img_path = os.path.join(images_dir, img_file)
        
        # Get corresponding XML file
        xml_file = os.path.splitext(img_file)[0] + '.xml'
        xml_path = os.path.join(annotations_dir, xml_file)
        
        if not os.path.exists(xml_path):
            print(f"Warning: No annotation found for {img_file}, skipping...")
            continue
        
        # Read image to get dimensions
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read {img_file}, skipping...")
            continue
        
        img_height, img_width = img.shape[:2]
        
        # Convert annotations
        yolo_annotations = convert_voc_to_yolo(xml_path, img_width, img_height)
        
        if not yolo_annotations:
            print(f"Warning: No valid annotations in {xml_file}, skipping...")
            continue
        
        # Copy image to train directory
        # Convert PNG to JPG for consistency
        output_img_name = f"img_{train_processed:05d}.jpg"
        output_img_path = os.path.join(train_img_dir, output_img_name)
        
        # Save as JPG
        cv2.imwrite(output_img_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Write YOLO format label file
        output_label_name = f"img_{train_processed:05d}.txt"
        output_label_path = os.path.join(train_label_dir, output_label_name)
        
        with open(output_label_path, 'w') as f:
            for class_id, x_center, y_center, width, height in yolo_annotations:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        train_processed += 1
        
        if (train_processed + 1) % 50 == 0:
            print(f"  Processed {train_processed} training images...")
    
    # Process validation images
    val_processed = 0
    for idx, img_file in enumerate(val_images):
        img_path = os.path.join(images_dir, img_file)
        
        # Get corresponding XML file
        xml_file = os.path.splitext(img_file)[0] + '.xml'
        xml_path = os.path.join(annotations_dir, xml_file)
        
        if not os.path.exists(xml_path):
            continue
        
        # Read image to get dimensions
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        img_height, img_width = img.shape[:2]
        
        # Convert annotations
        yolo_annotations = convert_voc_to_yolo(xml_path, img_width, img_height)
        
        if not yolo_annotations:
            continue
        
        # Copy image to val directory
        output_img_name = f"img_{val_processed:05d}.jpg"
        output_img_path = os.path.join(val_img_dir, output_img_name)
        
        # Save as JPG
        cv2.imwrite(output_img_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Write YOLO format label file
        output_label_name = f"img_{val_processed:05d}.txt"
        output_label_path = os.path.join(val_label_dir, output_label_name)
        
        with open(output_label_path, 'w') as f:
            for class_id, x_center, y_center, width, height in yolo_annotations:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        val_processed += 1
        
        if (val_processed + 1) % 50 == 0:
            print(f"  Processed {val_processed} validation images...")
    
    print(f"\nConversion complete!")
    print(f"  Training images: {train_processed}")
    print(f"  Validation images: {val_processed}")
    print(f"  Total: {train_processed + val_processed}")
    
    return train_processed + val_processed

if __name__ == "__main__":
    print("=" * 60)
    print("Converting Pascal VOC to YOLO Format")
    print("=" * 60)
    
    if not os.path.exists("images"):
        print("Error: 'images' directory not found!")
        exit(1)
    
    if not os.path.exists("annotations"):
        print("Error: 'annotations' directory not found!")
        exit(1)
    
    # Process images and annotations
    total = process_images_and_annotations(
        images_dir="images",
        annotations_dir="annotations",
        output_base="yolo_dataset",
        train_split=0.8
    )
    
    print("\n" + "=" * 60)
    print("Dataset ready for YOLO training!")
    print("=" * 60)
    print("\nNext step: Run train_yolo.py to train the model.")

