# Push Code to GitHub - Step by Step Guide

## 🚀 Quick Steps

### Step 1: Run Setup Script
```bash
python setup_github.py
```

### Step 2: Create GitHub Repository

1. Go to: **https://github.com/new**
2. Fill in:
   - **Repository name**: `Plate_Recognition` (or your choice)
   - **Description**: `Car and License Plate Recognition using YOLO and OCR`
   - **Visibility**: Public (recommended) or Private
   - **⚠️ IMPORTANT**: Do NOT check "Add a README file", "Add .gitignore", or "Choose a license"
3. Click **"Create repository"**

### Step 3: Push Your Code

After creating the repository, GitHub will show you commands. Use these:

```bash
# Add remote (replace YOUR_USERNAME and REPO_NAME)
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# Rename branch to main (if needed)
git branch -M main

# Push code
git push -u origin main
```

### Step 4: Get Your Colab Link

After pushing, your Colab link will be:

```
https://colab.research.google.com/github/YOUR_USERNAME/REPO_NAME/blob/main/Car_Plate_Recognition_Colab.ipynb
```

Replace:
- `YOUR_USERNAME` with your GitHub username
- `REPO_NAME` with your repository name

---

## 📋 Alternative: Manual Setup

If you prefer to do it manually:

### 1. Initialize Git (if not done)
```bash
git init
```

### 2. Add Files
```bash
git add *.py *.ipynb *.md *.txt *.yaml .gitignore .gitattributes
git add yolo_dataset/dataset.yaml
```

### 3. Commit
```bash
git commit -m "Initial commit: Car and License Plate Recognition System"
```

### 4. Create Repository on GitHub
- Go to https://github.com/new
- Create repository (don't initialize it)

### 5. Push
```bash
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git
git branch -M main
git push -u origin main
```

---

## 🔗 Your Colab Link Format

Once pushed, use this link in Google Colab:

```
https://colab.research.google.com/github/YOUR_USERNAME/REPO_NAME/blob/main/Car_Plate_Recognition_Colab.ipynb
```

### Example:
If your username is `john` and repo is `Plate_Recognition`:
```
https://colab.research.google.com/github/john/Plate_Recognition/blob/main/Car_Plate_Recognition_Colab.ipynb
```

---

## ✅ What Gets Pushed

**Included:**
- ✅ All Python scripts (`.py`)
- ✅ Jupyter notebook (`.ipynb`)
- ✅ Documentation (`.md`)
- ✅ Configuration files (`.yaml`, `.txt`)
- ✅ `yolo_dataset/dataset.yaml` (config only)

**Excluded (too large):**
- ❌ Model files (`*.pt`, `*.pth`)
- ❌ Image datasets (`yolo_dataset/images/`)
- ❌ Label files (`yolo_dataset/labels/`)
- ❌ Output folders (`runs/`, `detected_cars/`)

---

## 🎯 After Pushing

1. **Open Colab Link**: Use the link format above
2. **In Colab, you'll need to:**
   - Upload dataset separately (or use Google Drive)
   - Train model (or upload trained model)
   - Run detection

---

## 💡 Tips

1. **Large Files**: If you need to include models/datasets, use Git LFS:
   ```bash
   git lfs install
   git lfs track "*.pt"
   git add .gitattributes
   git commit -m "Add Git LFS tracking"
   ```

2. **Private Repo**: If using private repo, you'll need to authenticate in Colab

3. **Update Code**: After making changes:
   ```bash
   git add .
   git commit -m "Update description"
   git push
   ```

---

## 🆘 Troubleshooting

### "Repository not found"
- Check your username and repo name are correct
- Make sure repository exists on GitHub

### "Authentication failed"
- Use GitHub Personal Access Token instead of password
- Or use SSH: `git@github.com:USERNAME/REPO.git`

### "Large files error"
- Use Git LFS for large files
- Or exclude them (already in .gitignore)

---

## 📝 Quick Reference

```bash
# Setup
python setup_github.py

# Create repo on GitHub (via web)
# Then push:
git remote add origin https://github.com/USERNAME/REPO.git
git push -u origin main

# Colab link:
https://colab.research.google.com/github/USERNAME/REPO/blob/main/Car_Plate_Recognition_Colab.ipynb
```

