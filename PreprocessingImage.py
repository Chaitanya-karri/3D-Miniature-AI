"""
preprocessImage.py

Tasks:
1. Read Image
2. Resize
3. Denoise
4. White Balance
5. Contrast Enhancement
6. Save Output
"""

import cv2
import numpy as np
import os



def white_balance(img):
    """
    Simple Gray World White Balance
    """
    img = img.astype(np.float32)

    b, g, r = cv2.split(img)

    b_avg = np.mean(b)
    g_avg = np.mean(g)
    r_avg = np.mean(r)

    gray = (b_avg + g_avg + r_avg) / 3

    b *= gray / b_avg
    g *= gray / g_avg
    r *= gray / r_avg

    balanced = cv2.merge([b, g, r])
    balanced = np.clip(balanced, 0, 255).astype(np.uint8)

    return balanced


def enhance_contrast(img):
    """
    Contrast enhancement using CLAHE
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def preprocess_image(
    input_path,
    output_path,
    width=1024,
    height=1024
):
    """
    Complete preprocessing pipeline
    """

    # --------------------------
    # Read Image
    # --------------------------
    image = cv2.imread(input_path)

    if image is None:
        raise FileNotFoundError(f"Cannot load image: {input_path}")

    print("✓ Image Loaded")

    # --------------------------
    # Resize
    # --------------------------
    image = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    print("✓ Image Resized")

    # --------------------------
    # Denoise
    # --------------------------
    image = cv2.fastNlMeansDenoisingColored(
        image,
        None,
        10,
        10,
        7,
        21
    )

    print("✓ Noise Removed")

    # --------------------------
    # White Balance
    # --------------------------
    image = white_balance(image)

    print("✓ White Balance Applied")

    # --------------------------
    # Contrast Enhancement
    # --------------------------
    image = enhance_contrast(image)

    print("✓ Contrast Enhanced")

    # --------------------------
    # Save
    # --------------------------
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cv2.imwrite(output_path, image)

    print(f"✓ Saved: {output_path}")

    return image


if __name__ == "__main__":

    INPUT_IMAGE = "Input/Test1.jpeg"
    OUTPUT_IMAGE = "Output/preprocessed_image.jpg"

    preprocess_image(
        INPUT_IMAGE,
        OUTPUT_IMAGE
    )

    print("\nPreprocessing Complete!")