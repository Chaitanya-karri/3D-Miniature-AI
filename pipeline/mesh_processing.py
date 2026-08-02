"""
============================================================
3D-Miniature-AI

Advanced Mesh Processing Module

Features:
- Load mesh
- Remove duplicate geometry
- Remove broken triangles
- Remove isolated components
- Normal correction
- Mesh smoothing
- Mesh simplification
- Quality optimization

Libraries:
- Open3D
- Trimesh

============================================================
"""


import os

import open3d as o3d
import trimesh


try:

    from utils import logger

except Exception:

    logger = None




# ==========================================================
# Load Mesh
# ==========================================================

def load_mesh(path):


    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Mesh not found: {path}"
        )


    if logger:

        logger.info(
            f"Loading mesh: {path}"
        )


    mesh = o3d.io.read_triangle_mesh(
        path
    )


    if mesh.is_empty():

        raise ValueError(
            "Loaded mesh is empty"
        )


    return mesh




# ==========================================================
# Clean Mesh
# ==========================================================

def clean_mesh(mesh):


    if logger:

        logger.info(
            "Cleaning mesh"
        )


    mesh.remove_duplicated_vertices()


    mesh.remove_duplicated_triangles()


    mesh.remove_degenerate_triangles()


    mesh.remove_non_manifold_edges()



    return mesh




# ==========================================================
# Remove Small Components
# ==========================================================

def remove_small_parts(

    mesh,

    min_faces=100

):


    triangle_clusters, cluster_n_triangles, _ = (
        mesh.cluster_connected_triangles()
    )


    triangle_clusters = (
        list(triangle_clusters)
    )


    remove_mask = []


    for cluster in triangle_clusters:


        if cluster_n_triangles[cluster] < min_faces:

            remove_mask.append(True)

        else:

            remove_mask.append(False)



    mesh.remove_triangles_by_mask(
        remove_mask
    )


    mesh.remove_unreferenced_vertices()


    return mesh




# ==========================================================
# Normals
# ==========================================================

def fix_normals(mesh):


    mesh.compute_vertex_normals()


    mesh.compute_triangle_normals()


    return mesh




# ==========================================================
# Smooth Mesh
# ==========================================================

def smooth_mesh(

    mesh,

    iterations=3

):


    if iterations > 0:


        mesh = (
            mesh.filter_smooth_laplacian(
                number_of_iterations=iterations
            )
        )



    mesh.compute_vertex_normals()


    return mesh




# ==========================================================
# Simplify Mesh
# ==========================================================

def simplify_mesh(

    mesh,

    target_faces=150000

):


    current_faces = len(
        mesh.triangles
    )


    if current_faces <= target_faces:


        return mesh



    if logger:

        logger.info(
            f"Simplifying mesh "
            f"{current_faces} -> {target_faces}"
        )



    mesh = (
        mesh.simplify_quadric_decimation(
            target_faces
        )
    )


    mesh.compute_vertex_normals()


    return mesh




# ==========================================================
# Save Mesh
# ==========================================================

def save_mesh(

    mesh,

    output

):


    os.makedirs(

        os.path.dirname(output),

        exist_ok=True

    )


    o3d.io.write_triangle_mesh(

        output,

        mesh,

        write_triangle_uvs=True

    )



    return output




# ==========================================================
# Main Processing Pipeline
# ==========================================================

def process_mesh(

    input_mesh,

    output_mesh="output/processed_mesh.glb",

    smooth=True,

    simplify=True

):


    if logger:

        logger.start_step(
            "Mesh Processing"
        )



    mesh = load_mesh(
        input_mesh
    )



    mesh = clean_mesh(
        mesh
    )



    mesh = remove_small_parts(
        mesh
    )



    mesh = fix_normals(
        mesh
    )



    if smooth:


        mesh = smooth_mesh(
            mesh
        )



    if simplify:


        mesh = simplify_mesh(
            mesh
        )



    save_mesh(

        mesh,

        output_mesh

    )



    if logger:

        logger.end_step(
            "Mesh Processing"
        )



    return output_mesh




# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":


    result = process_mesh(

        "output/generated_mesh.glb"

    )


    print(

        "Processed:",
        result

    )