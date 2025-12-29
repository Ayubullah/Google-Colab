"""
Script to help set up GitHub repository and push code.
Run this script to prepare your repository for GitHub.
"""

import os
import subprocess
import sys

def run_command(cmd, check=True):
    """Run a shell command."""
    try:
        result = subprocess.run(cmd, shell=True, check=check, capture_output=True, text=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.stderr}")
        return None

def check_git_installed():
    """Check if git is installed."""
    result = run_command("git --version", check=False)
    if result:
        print(f"✓ Git is installed: {result}")
        return True
    else:
        print("✗ Git is not installed. Please install Git first:")
        print("  https://git-scm.com/downloads")
        return False

def initialize_git_repo():
    """Initialize git repository if not already initialized."""
    if os.path.exists(".git"):
        print("✓ Git repository already initialized")
        return True
    
    print("\nInitializing git repository...")
    result = run_command("git init")
    if result is not None:
        print("✓ Git repository initialized")
        return True
    return False

def create_gitignore():
    """Ensure .gitignore exists."""
    if os.path.exists(".gitignore"):
        print("✓ .gitignore already exists")
    else:
        print("⚠ .gitignore not found, but we'll create one")

def add_files():
    """Add files to git staging."""
    print("\nAdding files to git...")
    
    # Add all Python files, notebooks, and config files
    files_to_add = [
        "*.py",
        "*.ipynb",
        "*.md",
        "*.txt",
        "*.yaml",
        ".gitignore",
        ".gitattributes",
        "yolo_dataset/dataset.yaml"  # Only the config, not images
    ]
    
    # Add files
    for pattern in files_to_add:
        run_command(f'git add {pattern}', check=False)
    
    # Add specific important files
    important_files = [
        "detect_car_plate.py",
        "train_yolo.py",
        "convert_voc_to_yolo.py",
        "prepare_dataset.py",
        "download_images.py",
        "run_detection.py",
        "resume_training.py",
        "Car_Plate_Recognition_Colab.ipynb",
        "README.md",
        "COLAB_SETUP_GUIDE.md",
        "GITHUB_COLAB_INTEGRATION.md",
        "requirements.txt",
        ".gitignore",
        ".gitattributes"
    ]
    
    added_count = 0
    for file in important_files:
        if os.path.exists(file):
            run_command(f'git add {file}', check=False)
            added_count += 1
    
    print(f"✓ Added {added_count} files to staging")
    return added_count > 0

def commit_files():
    """Commit files."""
    print("\nCommitting files...")
    result = run_command('git commit -m "Initial commit: Car and License Plate Recognition System"', check=False)
    if result:
        print("✓ Files committed")
        return True
    else:
        print("⚠ No changes to commit or commit failed")
        return False

def get_repo_info():
    """Get repository information and provide instructions."""
    print("\n" + "=" * 60)
    print("GitHub Repository Setup Instructions")
    print("=" * 60)
    
    print("\n1. Go to GitHub and create a new repository:")
    print("   https://github.com/new")
    print("\n2. Repository name (suggested): Plate_Recognition")
    print("   Description: Car and License Plate Recognition using YOLO and OCR")
    print("   Visibility: Public (recommended) or Private")
    print("   DO NOT initialize with README, .gitignore, or license")
    print("\n3. After creating the repository, GitHub will show you commands.")
    print("   Use these commands (replace YOUR_USERNAME and REPO_NAME):")
    print("\n   git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git")
    print("   git branch -M main")
    print("   git push -u origin main")
    print("\n4. After pushing, your Colab link will be:")
    print("   https://colab.research.google.com/github/YOUR_USERNAME/REPO_NAME/blob/main/Car_Plate_Recognition_Colab.ipynb")
    print("\n" + "=" * 60)

def main():
    print("=" * 60)
    print("GitHub Repository Setup Helper")
    print("=" * 60)
    
    # Check git
    if not check_git_installed():
        return
    
    # Initialize repo
    if not initialize_git_repo():
        return
    
    # Check/create .gitignore
    create_gitignore()
    
    # Add files
    if not add_files():
        print("⚠ No files to add")
        return
    
    # Commit
    commit_files()
    
    # Show instructions
    get_repo_info()
    
    print("\n✓ Setup complete! Follow the instructions above to push to GitHub.")

if __name__ == "__main__":
    main()

