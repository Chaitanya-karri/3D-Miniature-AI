"""
============================================================
3D-Miniature-AI

Advanced Mesh Repair Module

Features:
- Mesh validation
- Hole repair
- Watertight conversion
- Normal fixing
- Non-manifold repair
- STL printing preparation

Libraries:
- Trimesh
- PyMeshFix

============================================================
"""


import os

import trimesh


try:

    import pymeshfix


    MESHFIX_AVAILABLE = True


except Exception:


    MESHFIX_AVAILABLE = False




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
            path
        )


    mesh = trimesh.load(
        path,
        force="mesh"
    )


    if isinstance(
        mesh,
        trimesh.Scene
    ):


        mesh = trimesh.util.concatenate(
            mesh.dump()
        )



    return mesh





# ==========================================================
# Basic Repair
# ==========================================================

def basic_repair(mesh):


    if logger:

        logger.info(
            "Running basic mesh repair"
        )


    mesh.remove_duplicate_faces()


    mesh.remove_degenerate_faces()


    mesh.remove_unreferenced_vertices()


    mesh.fix_normals()



    return mesh





# ==========================================================
# PyMeshFix Repair
# ==========================================================

def meshfix_repair(mesh):


    if not MESHFIX_AVAILABLE:


        if logger:

            logger.warning(
                "PyMeshFix unavailable"
            )


        return mesh




    if logger:

        logger.info(
            "Running PyMeshFix"
        )



    vertices = mesh.vertices


    faces = mesh.faces



    fixer = pymeshfix.MeshFix(

        vertices,

        faces

    )


    fixer.repair(

        verbose=False

    )


    repaired = trimesh.Trimesh(

        vertices=fixer.v,

        faces=fixer.f,

        process=True

    )


    return repaired





# ==========================================================
# Make Watertight
# ==========================================================

def make_watertight(mesh):


    try:


        if not mesh.is_watertight:


            if logger:

                logger.info(
                    "Applying watertight repair"
                )


            mesh.fill_holes()



    except Exception as error:


        if logger:

            logger.warning(
                f"Watertight failed: {error}"
            )


    return mesh





# ==========================================================
# Validation
# ==========================================================

def validate_mesh(mesh):


    result = {


        "vertices":
            len(mesh.vertices),


        "faces":
            len(mesh.faces),


        "watertight":
            mesh.is_watertight,


        "volume":
            mesh.volume

    }


    return result





# ==========================================================
# Save
# ==========================================================

def save_mesh(

    mesh,

    output

):


    os.makedirs(

        os.path.dirname(output),

        exist_ok=True

    )


    mesh.export(

        output

    )


    return output




# ==========================================================
# Main Repair Pipeline
# ==========================================================

def repair_mesh(

    input_mesh,

    output_mesh="output/repaired_mesh.glb"

):


    if logger:

        logger.start_step(
            "Mesh Repair"
        )



    mesh = load_mesh(

        input_mesh

    )



    mesh = basic_repair(

        mesh

    )



    mesh = meshfix_repair(

        mesh

    )



    mesh = make_watertight(

        mesh

    )



    info = validate_mesh(

        mesh

    )


    if logger:

        logger.info(
            f"Mesh status: {info}"
        )



    save_mesh(

        mesh,

        output_mesh

    )



    if logger:

        logger.end_step(
            "Mesh Repair"
        )



    return output_mesh





# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":


    result = repair_mesh(

        "output/processed_mesh.glb"

    )


    print(

        "Repaired:",
        result

    )