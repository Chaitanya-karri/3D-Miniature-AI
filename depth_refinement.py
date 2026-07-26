"""
depth_refinement.py

Operations:
1. Bilateral Filter
2. Gaussian Filter
3. Guided Filter
4. Edge Refinement

Input:
depth.png

Output:
refined_depth.png
"""


import cv2
import numpy as np


# -----------------------------------
# Bilateral Filtering
# -----------------------------------

def bilateral_filter(depth):

    refined = cv2.bilateralFilter(
        depth,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )

    return refined



# -----------------------------------
# Gaussian Filtering
# -----------------------------------

def gaussian_filter(depth):

    refined = cv2.GaussianBlur(
        depth,
        (5,5),
        0
    )

    return refined



# -----------------------------------
# Guided Filter
# -----------------------------------

def guided_filter(
        image,
        depth
):

    """
    Guided filtering using OpenCV ximgproc
    """

    guide = image

    guided = cv2.ximgproc.guidedFilter(
        guide=guide,
        src=depth,
        radius=8,
        eps=0.01
    )

    return guided



# -----------------------------------
# Edge Refinement
# -----------------------------------

def edge_refinement(depth):

    edges = cv2.Canny(
        depth,
        50,
        150
    )


    edges = cv2.dilate(
        edges,
        np.ones((3,3),np.uint8),
        iterations=1
    )


    refined = cv2.addWeighted(
        depth,
        1.2,
        edges,
        -0.2,
        0
    )


    return refined



# -----------------------------------
# Complete Pipeline
# -----------------------------------

def refine_depth(
        depth_path,
        image_path,
        output_path
):


    # Load depth map

    depth = cv2.imread(
        depth_path,
        cv2.IMREAD_GRAYSCALE
    )


    if depth is None:
        raise FileNotFoundError(
            "Depth image not found"
        )


    print(
        "✓ Depth loaded"
    )



    # Load RGB guide image

    image = cv2.imread(
        image_path
    )


    if image is None:
        raise FileNotFoundError(
            "Guide image not found"
        )



    # 1. Bilateral

    depth = bilateral_filter(
        depth
    )

    print(
        "✓ Bilateral Filter"
    )



    # 2. Gaussian

    depth = gaussian_filter(
        depth
    )

    print(
        "✓ Gaussian Filter"
    )



    # 3. Guided Filter

    if hasattr(cv2,"ximgproc"):

        depth = guided_filter(
            image,
            depth
        )

        print(
            "✓ Guided Filter"
        )

    else:

        print(
            "⚠ ximgproc unavailable - skipped"
        )



    # 4. Edge Refinement

    depth = edge_refinement(
        depth
    )

    print(
        "✓ Edge Refinement"
    )



    # Save

    cv2.imwrite(
        output_path,
        depth
    )


    print(
        "Saved:",
        output_path
    )


    return depth



# -----------------------------------
# Run
# -----------------------------------

if __name__ == "__main__":


    DEPTH_IMAGE = (
        "Output/depth.png"
    )


    RGB_IMAGE = (
        "Output/preprocessed_image.jpg"
    )


    OUTPUT = (
        "Output/refined_depth.png"
    )


    refine_depth(
        DEPTH_IMAGE,
        RGB_IMAGE,
        OUTPUT
    )


    print(
        "\nDepth Refinement Complete"
    )