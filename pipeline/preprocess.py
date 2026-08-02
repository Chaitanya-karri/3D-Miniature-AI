"""
============================================================
3D-Miniature-AI

Advanced Image Preprocessing Module

Functions:
- Image loading
- EXIF correction
- Resize
- Noise removal
- White balance
- CLAHE enhancement
- Sharpening
- Background preparation
- Alpha image support
- Pipeline logging

============================================================
"""


import os
import cv2
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps


# Safe project imports

try:
    from utils import logger
except Exception:
    logger = None



# ==========================================================
# Image Loader
# ==========================================================

def load_image(path):

    if logger:
        logger.info(
            f"Loading image: {path}"
        )


    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Image not found: {path}"
        )


    image = Image.open(path)

    image = ImageOps.exif_transpose(
        image
    )


    image = image.convert(
        "RGB"
    )


    return np.array(image)




# ==========================================================
# Resize
# ==========================================================

def resize_image(
        image,
        size=1024
):


    h, w = image.shape[:2]


    scale = min(
        size / w,
        size / h
    )


    new_w = int(
        w * scale
    )


    new_h = int(
        h * scale
    )


    resized = cv2.resize(
        image,
        (new_w,new_h),
        interpolation=cv2.INTER_LANCZOS4
    )


    canvas = np.zeros(
        (
            size,
            size,
            3
        ),
        dtype=np.uint8
    )


    x = (
        size-new_w
    )//2


    y = (
        size-new_h
    )//2


    canvas[
        y:y+new_h,
        x:x+new_w
    ] = resized


    return canvas




# ==========================================================
# White Balance
# ==========================================================

def white_balance(image):


    result = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    )


    l,a,b = cv2.split(
        result
    )


    avg_a = np.mean(a)

    avg_b = np.mean(b)


    a = a - (
        (avg_a-128)
        *
        (l/255.0)
        *
        1.1
    )


    b = b - (
        (avg_b-128)
        *
        (l/255.0)
        *
        1.1
    )


    result = cv2.merge(
        [
            l,
            a.astype(np.uint8),
            b.astype(np.uint8)
        ]
    )


    return cv2.cvtColor(
        result,
        cv2.COLOR_LAB2RGB
    )




# ==========================================================
# Denoising
# ==========================================================

def denoise(image):


    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        10,
        10,
        7,
        21
    )




# ==========================================================
# Contrast Enhancement
# ==========================================================

def enhance_contrast(image):


    lab = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    )


    l,a,b = cv2.split(
        lab
    )


    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8,8)
    )


    l = clahe.apply(
        l
    )


    merged = cv2.merge(
        [
            l,
            a,
            b
        ]
    )


    return cv2.cvtColor(
        merged,
        cv2.COLOR_LAB2RGB
    )




# ==========================================================
# Sharpen
# ==========================================================

def sharpen(image):


    kernel = np.array(
        [
            [0,-1,0],
            [-1,5,-1],
            [0,-1,0]
        ]
    )


    return cv2.filter2D(
        image,
        -1,
        kernel
    )




# ==========================================================
# Save Image
# ==========================================================

def save_image(
        image,
        path
):


    Path(
        path
    ).parent.mkdir(
        parents=True,
        exist_ok=True
    )


    Image.fromarray(
        image
    ).save(
        path
    )



# ==========================================================
# Main Preprocessing Pipeline
# ==========================================================

def preprocess_image(
        input_path,
        output_path="output/preprocessed.png",
        size=1024
):


    if logger:
        logger.start_step(
            "Image preprocessing"
        )


    image = load_image(
        input_path
    )


    image = resize_image(
        image,
        size
    )


    image = white_balance(
        image
    )


    image = denoise(
        image
    )


    image = enhance_contrast(
        image
    )


    image = sharpen(
        image
    )


    save_image(
        image,
        output_path
    )


    if logger:
        logger.end_step(
            "Image preprocessing"
        )


    return output_path




# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":


    result = preprocess_image(
        "input/image.jpg"
    )


    print(
        "Preprocessed:",
        result
    )