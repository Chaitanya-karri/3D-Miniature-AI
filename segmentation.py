"""
segmentation.py

Tasks:
1. Load image
2. YOLO11-Seg object detection
3. SAM2 mask refinement
4. Save final segmentation mask
"""


import cv2
import numpy as np
import torch

from ultralytics import YOLO

from PIL import Image


# -----------------------------
# YOLO11 Segmentation
# -----------------------------

def yolo_segmentation(
        image_path,
        model_path="yolo11n-seg.pt"
):

    model = YOLO(model_path)

    results = model(
        image_path
    )

    result = results[0]

    if result.masks is None:
        raise Exception(
            "No object detected"
        )


    mask = result.masks.data[0]

    mask = mask.cpu().numpy()

    mask = (
        mask * 255
    ).astype(np.uint8)


    return mask



# -----------------------------
# SAM2 Refinement
# -----------------------------

def sam2_refine(
        image_path,
        yolo_mask
):

    """
    SAM2 improves object boundary
    """

    # Placeholder:
    # SAM2 requires:
    # - model checkpoint
    # - predictor
    # - prompt points/boxes


    refined_mask = yolo_mask


    return refined_mask



# -----------------------------
# Save Mask
# -----------------------------

def save_mask(
        mask,
        output_path
):

    cv2.imwrite(
        output_path,
        mask
    )

    print(
        "Saved:",
        output_path
    )



# -----------------------------
# Main Pipeline
# -----------------------------

def segment_image(
        image_path,
        output_mask
):

    print(
        "Running YOLO11-Seg..."
    )


    yolo_mask = yolo_segmentation(
        image_path
    )


    print(
        "YOLO mask generated"
    )


    print(
        "Refining with SAM2..."
    )


    final_mask = sam2_refine(
        image_path,
        yolo_mask
    )


    save_mask(
        final_mask,
        output_mask
    )


    return final_mask



if __name__ == "__main__":


    INPUT = (
        "Output/preprocessed_image.jpg"
    )

    OUTPUT = (
        "Output/object_mask.png"
    )


    segment_image(
        INPUT,
        OUTPUT
    )

    print(
        "Segmentation Complete"
    )