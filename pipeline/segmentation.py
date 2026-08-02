"""
============================================================
3D-Miniature-AI

Advanced Object Segmentation Module

Model:
    Meta SAM2

Functions:
    - Load SAM2
    - Automatic object detection
    - Generate mask
    - Remove background
    - Create RGBA image
    - Save segmentation outputs

============================================================
"""


import os
import cv2
import numpy as np

from pathlib import Path
from PIL import Image


try:
    from utils import logger
except Exception:
    logger = None



# ==========================================================
# SAM2 Availability
# ==========================================================

SAM2_AVAILABLE = False


try:

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    SAM2_AVAILABLE = True


except Exception as e:

    if logger:
        logger.warning(
            f"SAM2 not available: {e}"
        )




# ==========================================================
# Model Loader
# ==========================================================

class SAM2Segmenter:


    def __init__(
        self,
        checkpoint=None,
        config=None,
        device="cuda"
    ):


        self.device = device


        self.predictor = None


        if not SAM2_AVAILABLE:

            if logger:
                logger.warning(
                    "Running segmentation fallback mode"
                )

            return



        if checkpoint is None:

            raise ValueError(
                "SAM2 checkpoint required"
            )


        if logger:
            logger.info(
                "Loading SAM2 model"
            )


        model = build_sam2(
            config,
            checkpoint,
            device=device
        )


        self.predictor = SAM2ImagePredictor(
            model
        )



# ==========================================================
# Automatic Mask
# ==========================================================

def create_fallback_mask(image):


    """
    Simple foreground extraction
    Used when SAM2 is unavailable
    """


    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )


    _,mask=cv2.threshold(
        gray,
        5,
        255,
        cv2.THRESH_BINARY
    )


    kernel=np.ones(
        (5,5),
        np.uint8
    )


    mask=cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )


    return mask





# ==========================================================
# SAM2 Prediction
# ==========================================================

def generate_mask(
        image,
        segmenter=None
):


    if segmenter is None or segmenter.predictor is None:


        return create_fallback_mask(
            image
        )



    predictor = segmenter.predictor


    predictor.set_image(
        image
    )


    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        multimask_output=True
    )


    best = np.argmax(
        scores
    )


    mask = masks[best]


    mask = (
        mask.astype(np.uint8)
        *
        255
    )


    return mask




# ==========================================================
# Apply Mask
# ==========================================================

def apply_mask(
        image,
        mask
):


    rgba=np.zeros(
        (
            image.shape[0],
            image.shape[1],
            4
        ),
        dtype=np.uint8
    )


    rgba[:,:,:3]=image


    rgba[:,:,3]=mask


    return rgba




# ==========================================================
# Save Result
# ==========================================================

def save_rgba(
        rgba,
        path
):


    Path(
        path
    ).parent.mkdir(
        parents=True,
        exist_ok=True
    )


    Image.fromarray(
        rgba,
        "RGBA"
    ).save(
        path
    )





# ==========================================================
# Main Function
# ==========================================================

def segment_object(
        image_path,
        output_path="output/segmented.png",
        segmenter=None
):


    if logger:

        logger.start_step(
            "SAM2 Segmentation"
        )



    image=cv2.imread(
        image_path
    )


    image=cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )



    mask=generate_mask(
        image,
        segmenter
    )


    rgba=apply_mask(
        image,
        mask
    )


    save_rgba(
        rgba,
        output_path
    )



    if logger:

        logger.end_step(
            "SAM2 Segmentation"
        )


    return output_path




# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":


    result=segment_object(
        "output/preprocessed.png"
    )


    print(
        "Segmentation saved:",
        result
    )