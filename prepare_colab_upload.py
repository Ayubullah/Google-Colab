"""
Script to prepare files for Google Colab upload.
Creates a ZIP file with only the necessary files.
"""

import os
import zipfile
import shutil
from pathlib import Path

def create_colab_zip(output_name="colab_project.zip"):
    """Create a ZIP file with files needed for Colab."""
    
    print("=" * 60)
    print("Preparing Files for Google Colab Upload")
    print("=" * 60)
    
    # Files and folders to include
    items_to_zip = []
    
    # Check what exists
    if os.path.exists("yolo_dataset"):
        items_to_zip.append("yolo_dataset")
        print("✓ Found yolo_dataset/")
    else:
        print("✗ yolo_dataset/ not found!")
        return False
    
    if os.path.exists("runs/detect/car_plate_detection/weights/best.pt"):
        items_to_zip.append("runs")
        print("✓ Found trained model (best.pt)")
    else:
        print("⚠ Trained model not found - you'll need to train in Colab")
    
    # Optional: include source images and annotations if they exist
    if os.path.exists("images") and os.path.exists("annotations"):
        print("✓ Found images/ and annotations/ (for training)")
        items_to_zip.append("images")
        items_to_zip.append("annotations")
    
    # Create ZIP file
    print(f"\nCreating ZIP file: {output_name}...")
    
    with zipfile.ZipFile(output_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for item in items_to_zip:
            if os.path.isfile(item):
                zipf.write(item)
                print(f"  Added file: {item}")
            elif os.path.isdir(item):
                for root, dirs, files in os.walk(item):
                    # Skip cache and temporary files
                    dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git', 'cache']]
                    
                    for file in files:
                        # Skip cache files
                        if not file.endswith(('.cache', '.pyc', '.tmp')):
                            file_path = os.path.join(root, file)
                            arcname = os.path.relpath(file_path, '.')
                            zipf.write(file_path, arcname)
                
                file_count = sum(len(files) for _, _, files in os.walk(item) 
                               if not any(d in _ for d in ['__pycache__', '.git', 'cache']))
                print(f"  Added folder: {item}/ ({file_count} files)")
    
    # Get file size
    size_mb = os.path.getsize(output_name) / (1024 * 1024)
    print(f"\n✓ ZIP file created: {output_name}")
    print(f"  Size: {size_mb:.2f} MB")
    
    if size_mb > 2000:
        print("\n⚠ Warning: File is larger than 2GB. Consider:")
        print("  - Uploading to Google Drive instead")
        print("  - Reducing dataset size")
        print("  - Excluding validation set if training")
    
    print("\n" + "=" * 60)
    print("Next Steps:")
    print("=" * 60)
    print("1. Upload this ZIP file to Google Colab")
    print("2. Extract it in Colab")
    print("3. Run the Car_Plate_Recognition_Colab.ipynb notebook")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    create_colab_zip()

