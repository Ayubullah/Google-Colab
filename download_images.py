"""
Script to download car and license plate images for dataset preparation.
Uses web scraping to download images from various sources.
"""

import os
import requests
from bs4 import BeautifulSoup
import urllib.request
from urllib.parse import urljoin, urlparse
import time
import random

def download_images_from_urls(urls, output_dir, max_images=100):
    """Download images from a list of URLs."""
    os.makedirs(output_dir, exist_ok=True)
    downloaded = 0
    
    for i, url in enumerate(urls[:max_images]):
        try:
            response = requests.get(url, timeout=10, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            if response.status_code == 200:
                ext = os.path.splitext(urlparse(url).path)[1] or '.jpg'
                filename = f"image_{downloaded:04d}{ext}"
                filepath = os.path.join(output_dir, filename)
                
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                downloaded += 1
                print(f"Downloaded {downloaded}/{max_images}: {filename}")
                
                if downloaded >= max_images:
                    break
                    
            time.sleep(0.5)  # Be respectful with requests
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            continue
    
    return downloaded

def download_car_images(output_dir="dataset/car", num_images=200):
    """Download car images from Unsplash."""
    print("Downloading car images...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Using Unsplash API (free, no key required for basic usage)
    # Alternative: Use a list of image URLs
    base_url = "https://source.unsplash.com/800x600/?car"
    
    downloaded = 0
    for i in range(num_images):
        try:
            url = f"{base_url}&sig={random.randint(1, 10000)}"
            response = requests.get(url, timeout=10, allow_redirects=True)
            
            if response.status_code == 200:
                filename = f"car_{i:04d}.jpg"
                filepath = os.path.join(output_dir, filename)
                
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                downloaded += 1
                
                if downloaded % 10 == 0:
                    print(f"Downloaded {downloaded}/{num_images} car images...")
                    
            time.sleep(1)  # Rate limiting
        except Exception as e:
            print(f"Error downloading car image {i}: {e}")
            continue
    
    print(f"Downloaded {downloaded} car images to {output_dir}")
    return downloaded

def download_plate_images(output_dir="dataset/license_plate", num_images=200):
    """Download license plate images."""
    print("Downloading license plate images...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Using Unsplash for license plate images
    base_url = "https://source.unsplash.com/400x200/?license,plate,number"
    
    downloaded = 0
    for i in range(num_images):
        try:
            url = f"{base_url}&sig={random.randint(1, 10000)}"
            response = requests.get(url, timeout=10, allow_redirects=True)
            
            if response.status_code == 200:
                filename = f"plate_{i:04d}.jpg"
                filepath = os.path.join(output_dir, filename)
                
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                downloaded += 1
                
                if downloaded % 10 == 0:
                    print(f"Downloaded {downloaded}/{num_images} plate images...")
                    
            time.sleep(1)  # Rate limiting
        except Exception as e:
            print(f"Error downloading plate image {i}: {e}")
            continue
    
    print(f"Downloaded {downloaded} license plate images to {output_dir}")
    return downloaded

def download_from_file_list(file_path, output_dir):
    """Download images from a text file containing URLs (one per line)."""
    if not os.path.exists(file_path):
        print(f"File {file_path} not found. Skipping...")
        return 0
    
    os.makedirs(output_dir, exist_ok=True)
    
    with open(file_path, 'r') as f:
        urls = [line.strip() for line in f if line.strip()]
    
    return download_images_from_urls(urls, output_dir)

if __name__ == "__main__":
    print("=" * 50)
    print("Image Downloader for Car and License Plate Dataset")
    print("=" * 50)
    
    # Download car images
    car_count = download_car_images("dataset/car", num_images=200)
    
    # Download license plate images
    plate_count = download_plate_images("dataset/license_plate", num_images=200)
    
    print("\n" + "=" * 50)
    print(f"Download complete!")
    print(f"Car images: {car_count}")
    print(f"License plate images: {plate_count}")
    print("=" * 50)
    print("\nNext step: Run prepare_dataset.py to organize the images for YOLO training.")

