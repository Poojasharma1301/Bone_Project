# -*- coding: utf-8 -*-
"""Major Project_YOLO_v8.ipynb - Anaconda Compatible Version"""

import os
import sys
import subprocess

# Ensure ultralytics is installed
subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "ultralytics"], check=True)

# Define home directory
HOME = os.getcwd()
print("Working Directory:", HOME)

# Install dependencies
subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "torch", "torchvision", "torchaudio"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "roboflow", "--quiet"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-U", "albumentations"], check=True)

# Import required modules
from IPython.display import display, Image
from ultralytics import YOLO
import albumentations as A

# Run checks
import ultralytics
ultralytics.checks()

# Create datasets directory if not exists
datasets_path = os.path.join(HOME, "datasets")
os.makedirs(datasets_path, exist_ok=True)

# Download dataset using Roboflow
from roboflow import Roboflow
rf = Roboflow(api_key="Kfwd6HUOF4dqFKFXQAsM")
project = rf.workspace("college-4ujqi").project("bone-2qyku")
dataset = project.version(1).download("yolov8")

# Print dataset paths
print("Dataset downloaded at:", dataset.location)

# Augmentation setup
transform = A.Compose([
    A.RandomCrop(height=640, width=640),
    A.HorizontalFlip(p=0.5),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

# Function to apply transformations
def process_image(image_path, bboxes):
    import cv2
    image = cv2.imread(image_path)
    transformed = transform(image=image, bboxes=bboxes, class_labels=["class"])
    return transformed['image'], transformed['bboxes'], transformed['class_labels']

# Training command (runs inside Anaconda)
train_command = [
    "yolo", "task=detect", "mode=train", 
    f"model=yolov8s.pt", f"data={dataset.location}/data.yaml", 
    "epochs=25", "imgsz=800", "plots=True"
]
subprocess.run(train_command, shell=True)

# Display results
train_results_path = os.path.join(datasets_path, "runs", "detect", "train")
if os.path.exists(train_results_path):
    display(Image(filename=os.path.join(train_results_path, "confusion_matrix.png"), width=800))
    display(Image(filename=os.path.join(train_results_path, "results.png"), width=600))
    display(Image(filename=os.path.join(train_results_path, "val_batch0_pred.jpg"), width=600))
else:
    print("Training results not found.")

print("Script execution completed.")
