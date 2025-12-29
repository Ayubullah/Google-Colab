# Google Colab Setup Guide

## 📋 What Files/Folders to Upload to Colab

### **Option 1: Minimal Setup (If you already have trained model)**

Upload these files/folders:

```
📁 Your Project
├── 📁 yolo_dataset/
│   ├── dataset.yaml
│   ├── 📁 images/
│   │   ├── 📁 train/ (all training images)
│   │   └── 📁 val/ (all validation images)
│   └── 📁 labels/
│       ├── 📁 train/ (all training labels)
│       └── 📁 val/ (all validation labels)
│
├── 📁 runs/
│   └── 📁 detect/
│       └── 📁 car_plate_detection/
│           └── 📁 weights/
│               └── best.pt (your trained model)
│
└── detect_car_plate.py (optional, for reference)
```

### **Option 2: Full Project (To train from scratch)**

Upload everything:
- `yolo_dataset/` folder
- `images/` folder (if you have source images)
- `annotations/` folder (if you have XML annotations)
- `convert_voc_to_yolo.py`
- `train_yolo.py`
- `detect_car_plate.py`

---

## 🚀 Step-by-Step Instructions

### **Step 1: Prepare Your Files**

1. **Create a ZIP file** containing:
   - `yolo_dataset/` folder (entire folder)
   - `runs/detect/car_plate_detection/weights/best.pt` (if you have it)

2. **OR** if you want to train in Colab:
   - `yolo_dataset/` folder
   - `images/` and `annotations/` folders (if converting from VOC)

### **Step 2: Open Google Colab**

1. Go to [Google Colab](https://colab.research.google.com/)
2. Click **File → New Notebook**
3. Click **Runtime → Change runtime type**
4. Select **GPU** as hardware accelerator
5. Click **Save**

### **Step 3: Upload the Notebook**

1. Upload `Car_Plate_Recognition_Colab.ipynb` to Colab
2. OR copy the cells from the notebook into a new Colab notebook

### **Step 4: Run the Cells**

1. **Cell 1**: Install dependencies (runs automatically)
2. **Cell 2**: Upload your ZIP file or individual files
3. **Cell 3**: Verify files are uploaded correctly
4. **Cell 4**: Train model (optional, skip if you have best.pt)
5. **Cell 5**: Test on uploaded image
6. **Cell 6**: Run OCR on detected plates
7. **Cell 7**: Process video (optional)
8. **Cell 8**: Download results

---

## 📦 Quick Upload Methods

### **Method 1: ZIP Upload (Recommended)**

1. Create a ZIP file:
   ```bash
   # On Windows (PowerShell)
   Compress-Archive -Path yolo_dataset, runs -DestinationPath colab_project.zip
   ```

2. In Colab, use the file uploader in Cell 2

### **Method 2: Google Drive**

1. Upload your files to Google Drive
2. Mount drive in Colab:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Copy files:
   ```python
   !cp -r /content/drive/MyDrive/your_project/* /content/
   ```

### **Method 3: Direct Upload (Small files only)**

Use Colab's file uploader for individual files (limited to ~100MB)

---

## 🎯 What You Need (Minimum)

**Essential files:**
- ✅ `yolo_dataset/dataset.yaml`
- ✅ `yolo_dataset/images/train/` (with images)
- ✅ `yolo_dataset/labels/train/` (with labels)
- ✅ `runs/detect/car_plate_detection/weights/best.pt` (trained model)

**Total size:** Usually 50-500 MB depending on dataset size

---

## ⚡ Tips

1. **Enable GPU**: Always use GPU runtime for faster training/inference
2. **Session Timeout**: Colab sessions timeout after 12 hours of inactivity
3. **Download Results**: Always download your trained model before session ends
4. **Storage**: Colab provides ~15GB free storage
5. **File Size**: Keep ZIP files under 2GB for easy upload

---

## 🔧 Troubleshooting

### **Issue: "Model not found"**
- Make sure `best.pt` is in `runs/detect/car_plate_detection/weights/`
- Or train the model first using Cell 4

### **Issue: "Dataset not found"**
- Verify `yolo_dataset/dataset.yaml` exists
- Check that paths in dataset.yaml are correct

### **Issue: "Out of memory"**
- Reduce batch size in training: `batch=8` instead of `batch=16`
- Use smaller model: `yolov8n.pt` instead of `yolov8s.pt`

### **Issue: "GPU not available"**
- Go to Runtime → Change runtime type → Select GPU
- Wait a few minutes for GPU to be allocated

---

## 📝 Example Folder Structure in Colab

After uploading, your Colab should have:

```
/content/
├── yolo_dataset/
│   ├── dataset.yaml
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── runs/
│   └── detect/
│       └── car_plate_detection/
│           └── weights/
│               └── best.pt
└── Car_Plate_Recognition_Colab.ipynb
```

---

## 🎓 Next Steps

1. Run the notebook cells in order
2. Test with your own images
3. Download the trained model
4. Use the model in your local project

---

**Need help?** Check the notebook comments or adjust the code for your specific needs!

