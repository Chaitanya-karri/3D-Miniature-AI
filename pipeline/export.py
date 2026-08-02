"""
============================================================
3D-Miniature-AI

Advanced 3D Export Module

Features:
- STL export
- OBJ export
- GLB export
- 3MF export
- Mesh validation
- Automatic output folders
- Format detection

Libraries:
- Trimesh
- lib3mf (optional)

============================================================
"""


import os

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
            f"Mesh missing: {path}"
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
# Validate
# ==========================================================

def validate(mesh):


    if len(mesh.vertices) == 0:

        raise ValueError(
            "Mesh has no vertices"
        )


    if len(mesh.faces) == 0:

        raise ValueError(
            "Mesh has no faces"
        )


    return True





# ==========================================================
# Export STL
# ==========================================================

def export_stl(

    mesh,

    path

):


    mesh.export(

        path,

        file_type="stl"

    )



# ==========================================================
# Export OBJ
# ==========================================================

def export_obj(

    mesh,

    path

):


    mesh.export(

        path,

        file_type="obj"

    )




# ==========================================================
# Export GLB
# ==========================================================

def export_glb(

    mesh,

    path

):


    mesh.export(

        path,

        file_type="glb"

    )





# ==========================================================
# Export 3MF
# ==========================================================

def export_3mf(

    mesh,

    path

):


    try:


        mesh.export(

            path,

            file_type="3mf"

        )


    except Exception as error:


        if logger:

            logger.warning(

                f"3MF export failed: {error}"

            )


        return False



    return True






# ==========================================================
# Main Export Pipeline
# ==========================================================

def export_model(

    input_mesh,

    output_dir="output",

    name="miniature"

):


    if logger:

        logger.start_step(
            "Model Export"
        )



    os.makedirs(

        output_dir,

        exist_ok=True

    )



    mesh = load_mesh(

        input_mesh

    )


    validate(

        mesh

    )



    files = {}



    # STL

    stl_path = os.path.join(

        output_dir,

        name + ".stl"

    )


    export_stl(

        mesh,

        stl_path

    )


    files["stl"] = stl_path



    # OBJ

    obj_path = os.path.join(

        output_dir,

        name + ".obj"

    )


    export_obj(

        mesh,

        obj_path

    )


    files["obj"] = obj_path



    # GLB

    glb_path = os.path.join(

        output_dir,

        name + ".glb"

    )


    export_glb(

        mesh,

        glb_path

    )


    files["glb"] = glb_path




    # 3MF

    mf_path = os.path.join(

        output_dir,

        name + ".3mf"

    )


    if export_3mf(

        mesh,

        mf_path

    ):


        files["3mf"] = mf_path




    if logger:

        logger.info(
            f"Export completed: {files}"
        )


        logger.end_step(
            "Model Export"
        )



    return files





# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":


    result = export_model(

        "output/repaired_mesh.glb"

    )


    print(

        result

    )