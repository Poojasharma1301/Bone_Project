from flask import Flask, render_template, request, redirect, url_for
import os
import cv2
import torch
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# Define upload and output directories
UPLOAD_FOLDER = "static/uploads/"
OUTPUT_FOLDER = "static/outputs/"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load YOLO model
model = YOLO("best.pt")

def process_image(image_path, output_path):
    """Runs YOLO model on the input image and saves the output."""
    results = model(image_path, save=True, show=False)
    
    # Get the output image path from YOLO results
    saved_dir = results[0].save_dir
    output_file = os.path.join(saved_dir, os.path.basename(image_path))
    
    # Move the processed image to the static outputs folder
    final_output_path = os.path.join(OUTPUT_FOLDER, os.path.basename(image_path))
    os.rename(output_file, final_output_path)
    
    return final_output_path

@app.route("/", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)
        
        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)

        if file:
            filename = secure_filename(file.filename)
            input_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(input_path)

            # Process image using YOLO
            output_path = process_image(input_path, OUTPUT_FOLDER)

            return render_template("index.html", input_image=input_path, output_image=output_path)

    return render_template("index.html", input_image=None, output_image=None)

if __name__ == "__main__":
    app.run(debug=True)
