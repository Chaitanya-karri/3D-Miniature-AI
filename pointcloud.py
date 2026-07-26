"""
pointcloud.py

Tasks:

1. Load RGB image
2. Load refined depth
3. Convert depth pixels to XYZ coordinates
4. Create Point Cloud
5. Save pointcloud.ply

Input:
    refined_depth.png

Output:
    pointcloud.ply
"""


import cv2
import numpy as np
import open3d as o3d



# ---------------------------------
# Depth to XYZ Conversion
# ---------------------------------

def depth_to_pointcloud(
        depth,
        image,
        fx=525.0,
        fy=525.0
):


    height, width = depth.shape


    # Camera center

    cx = width / 2
    cy = height / 2



    points = []
    colors = []


    for v in range(height):

        for u in range(width):


            Z = depth[v,u] / 255.0


            # Remove invalid depth

            if Z <= 0:
                continue



            X = (
                (u-cx)
                * Z
                / fx
            )


            Y = (
                (v-cy)
                * Z
                / fy
            )


            points.append(
                [
                    X,
                    Y,
                    Z
                ]
            )


            # RGB color

            color = image[v,u] / 255.0


            colors.append(
                [
                    color[2],
                    color[1],
                    color[0]
                ]
            )



    return (
        np.array(points),
        np.array(colors)
    )



# ---------------------------------
# Create Point Cloud
# ---------------------------------

def create_pointcloud(
        depth_path,
        image_path,
        output_path
):


    # Load depth

    depth = cv2.imread(
        depth_path,
        cv2.IMREAD_GRAYSCALE
    )


    if depth is None:
        raise FileNotFoundError(
            "Depth file missing"
        )


    # Load RGB

    image = cv2.imread(
        image_path
    )


    if image is None:
        raise FileNotFoundError(
            "Image file missing"
        )



    print(
        "✓ Images loaded"
    )



    # Convert

    points, colors = depth_to_pointcloud(
        depth,
        image
    )


    print(
        "Points created:",
        len(points)
    )



    # Open3D object

    cloud = o3d.geometry.PointCloud()



    cloud.points = o3d.utility.Vector3dVector(
        points
    )


    cloud.colors = o3d.utility.Vector3dVector(
        colors
    )



    # Save PLY

    o3d.io.write_point_cloud(
        output_path,
        cloud
    )


    print(
        "✓ Saved:",
        output_path
    )


    return cloud



# ---------------------------------
# Run
# ---------------------------------

if __name__ == "__main__":


    DEPTH = (
        "Output/refined_depth.png"
    )


    IMAGE = (
        "Output/preprocessed_image.jpg"
    )


    OUTPUT = (
        "Output/pointcloud.ply"
    )


    create_pointcloud(
        DEPTH,
        IMAGE,
        OUTPUT
    )


    print(
        "\nPoint Cloud Generation Complete"
    )