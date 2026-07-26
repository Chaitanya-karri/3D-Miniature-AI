"""
depth_estimation.py

Tasks:
1. Load image
2. Load Depth Anything V2 model
3. Estimate depth
4. Normalize depth
5. Save depth.png
"""


import torch
import cv2
import numpy as np

from PIL import Image

from transformers import pipeline



# ---------------------------------
# Load Depth Anything V2 Model
# ---------------------------------

def load_depth_model():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    depth_model = pipeline(
        task="depth-estimation",
        model="depth-anything/Depth-Anything-V2-Large-hf",
        device=0 if device=="cuda" else -1
    )


    print(
        f"Depth Model Loaded on {device}"
    )


    return depth_model



# ---------------------------------
# Generate Depth Map
# ---------------------------------

def estimate_depth(
        image_path,
        output_path
):

    model = load_depth_model()


    # Read Image
    image = Image.open(
        image_path
    ).convert("RGB")


    print(
        "Image Loaded"
    )


    # Predict Depth

    result = model(
        image
    )


    depth = result["depth"]


    # Convert PIL → numpy

    depth = np.array(
        depth
    )


    # Normalize 0-255

    depth = cv2.normalize(
        depth,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )


    depth = depth.astype(
        np.uint8
    )


    # Save

    cv2.imwrite(
        output_path,
        depth
    )


    print(
        "Depth saved:",
        output_path
    )


    return depth



# ---------------------------------
# Run
# ---------------------------------

if __name__ == "__main__":


    INPUT_IMAGE = (
        "Output/preprocessed_image.jpg"
    )


    OUTPUT_DEPTH = (
        "Output/depth.png"
    )


    estimate_depth(
        INPUT_IMAGE,
        OUTPUT_DEPTH
    )


    print(
        "Depth Estimation Complete"
    )