"""
mesh_reconstruction.py

Input:
    pointcloud.ply

Method:
    Poisson Surface Reconstruction

Output:
    mesh.obj
"""


import os

# Enable CPU parallel processing
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"


import open3d as o3d
import numpy as np



# -----------------------------------
# Load Point Cloud
# -----------------------------------

def load_pointcloud(path):

    print("Loading point cloud...")

    cloud = o3d.io.read_point_cloud(path)

    if cloud.is_empty():
        raise Exception(
            "Point cloud is empty"
        )

    print(
        "✓ Points:",
        len(cloud.points)
    )

    return cloud



# -----------------------------------
# Estimate Normals
# -----------------------------------

def estimate_normals(cloud):

    print("Estimating normals...")

    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.05,
            max_nn=50
        )
    )


    cloud.orient_normals_consistent_tangent_plane(
        50
    )


    print(
        "✓ Normals completed"
    )

    return cloud



# -----------------------------------
# Poisson Reconstruction
# -----------------------------------

def poisson_reconstruction(
        cloud,
        depth=8
):

    print(
        "Running Poisson Reconstruction..."
    )

    mesh, densities = (
        o3d.geometry.TriangleMesh
        .create_from_point_cloud_poisson(
            cloud,
            depth=depth,
            width=0,
            scale=1.1,
            linear_fit=True
        )
    )


    print(
        "✓ Poisson completed"
    )


    densities = np.asarray(
        densities
    )


    # Remove only very bad floating areas
    threshold = np.quantile(
        densities,
        0.005
    )


    remove_mask = (
        densities < threshold
    )


    mesh.remove_vertices_by_mask(
        remove_mask
    )


    print(
        "✓ Mesh cleaned"
    )


    return mesh



# -----------------------------------
# Mesh Optimization
# -----------------------------------

def optimize_mesh(mesh):


    print(
        "Optimizing mesh..."
    )


    mesh.remove_degenerate_triangles()

    mesh.remove_duplicated_triangles()

    mesh.remove_duplicated_vertices()

    mesh.remove_non_manifold_edges()


    mesh.compute_vertex_normals()


    print(
        "✓ Optimization complete"
    )


    return mesh



# -----------------------------------
# Save OBJ
# -----------------------------------

def save_mesh(
        mesh,
        output
):

    print(
        "Saving mesh..."
    )


    o3d.io.write_triangle_mesh(
        output,
        mesh,
        write_triangle_uvs=False
    )


    print(
        "✓ Saved:",
        output
    )



# -----------------------------------
# Complete Pipeline
# -----------------------------------

def reconstruct_mesh(
        pointcloud_path,
        output_path
):


    cloud = load_pointcloud(
        pointcloud_path
    )


    cloud = estimate_normals(
        cloud
    )


    mesh = poisson_reconstruction(
        cloud,
        depth=8
    )


    mesh = optimize_mesh(
        mesh
    )


    save_mesh(
        mesh,
        output_path
    )


    return mesh



# -----------------------------------
# Run
# -----------------------------------

if __name__ == "__main__":


    INPUT = (
        "Output/pointcloud.ply"
    )


    OUTPUT = (
        "Output/mesh.obj"
    )


    reconstruct_mesh(
        INPUT,
        OUTPUT
    )


    print(
        "\n=========="
    )

    print(
        "Mesh Reconstruction Complete"
    )

    print(
        "=========="
    )