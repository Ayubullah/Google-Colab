# Car and License Plate Recognition System

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/Car_Plate_Recognition_Colab.ipynb)

A complete system for detecting cars, extracting license plates, and reading plate numbers using YOLO object detection and OCR.

## Features

- **Image Download**: Automatically download car and license plate images for dataset creation
- **Dataset Preparation**: Organize images and create YOLO-compatible annotations
- **YOLO Training**: Train custom YOLO models for car and license plate detection
- **Real-time Detection**: Detect cars and license plates from camera feed
- **OCR Recognition**: Read license plate numbers using EasyOCR
- **Auto-save**: Automatically save detected images with annotations

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. For better OCR performance, ensure you have CUDA installed if using GPU.

## Usage

### Step 1: Download Images

Download car and license plate images for training:

```bash
python download_images.py
```

This will download images to:
- `dataset/car/` - Car images
- `dataset/license_plate/` - License plate images

### Step 2: Prepare Dataset

Organize images into YOLO format:

```bash
python prepare_dataset.py
```

This creates:
- `yolo_dataset/images/train/` - Training images
- `yolo_dataset/images/val/` - Validation images
- `yolo_dataset/labels/train/` - Training labels
- `yolo_dataset/labels/val/` - Validation labels
- `yolo_dataset/dataset.yaml` - Dataset configuration

**Note**: For better results, manually annotate images using LabelImg:
```bash
pip install labelImg
labelImg
```
Set format to YOLO and annotate cars (class 0) and license plates (class 1).

### Step 3: Train YOLO Model

Train the YOLO model:

```bash
python train_yolo.py
```

Options:
- `--model n|s|m|l|x` - Model size (nano to xlarge, default: n)
- `--epochs N` - Number of epochs (default: 100)
- `--batch N` - Batch size (default: 16)
- `--device cpu|cuda` - Device (default: auto)

Example:
```bash
python train_yolo.py --model s --epochs 150 --batch 32
```

Trained models will be saved in `runs/detect/car_plate_detection/weights/`

### Step 4: Run Detection

Run real-time detection from camera:

```bash
python detect_car_plate.py
```

Options:
- `--model PATH` - Path to trained model (default: runs/detect/car_plate_detection/weights/best.pt)
- `--camera N` - Camera index (default: 0)
- `--confidence FLOAT` - Confidence threshold (default: 0.5)
- `--save-dir DIR` - Directory to save images (default: detected_cars)
- `--no-display` - Don't show video feed

Example:
```bash
python detect_car_plate.py --camera 0 --confidence 0.6 --save-dir my_detections
```

## Controls

- **'q'** - Quit detection
- **'s'** - Manually save current frame

## Output

Detected images are saved to the specified directory (default: `detected_cars/`) with:
- Annotated images showing bounding boxes
- Text files containing detected plate numbers

## Project Structure

```
Plate_recognization/
├── download_images.py      # Download car and plate images
├── prepare_dataset.py      # Prepare YOLO dataset
├── train_yolo.py          # Train YOLO model
├── detect_car_plate.py    # Main detection script
├── requirements.txt       # Python dependencies
├── dataset/              # Raw downloaded images
│   ├── car/
│   └── license_plate/
├── yolo_dataset/         # YOLO-formatted dataset
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── dataset.yaml
└── detected_cars/        # Saved detection results
```

## Notes

1. **Model Training**: For best results, use manually annotated data with LabelImg
2. **OCR Accuracy**: OCR works best with clear, high-contrast license plate images
3. **Performance**: Detection runs every 5th frame for better performance
4. **Auto-save**: Images are automatically saved when cars are detected (throttled to once per 3 seconds)

## Troubleshooting

- **Model not found**: If using pre-trained model, it will download automatically
- **Low detection accuracy**: Train with more annotated images
- **OCR errors**: Ensure license plates are clearly visible and well-lit
- **Camera issues**: Check camera index with `--camera` parameter

## License

This project is for educational purposes.

