"""
============================================================
3D-Miniature-AI Pipeline Package

Main AI Pipeline Components:

- Image preprocessing
- Object segmentation
- 3D generation
- Mesh processing
- Mesh repair
- Export

Safe dynamic imports
============================================================
"""


import importlib
import logging


logger = logging.getLogger(
    "3D-Miniature-AI"
)



# ---------------------------------------------------------
# Safe Import Function
# ---------------------------------------------------------

def _safe_import(module, name):

    try:

        mod = importlib.import_module(
            module,
            package=__name__
        )

        return getattr(
            mod,
            name
        )


    except Exception as error:

        logger.warning(
            f"Could not load {module}.{name}: {error}"
        )

        return None



# ---------------------------------------------------------
# Pipeline Components
# ---------------------------------------------------------

preprocess_image = _safe_import(
    ".preprocess",
    "preprocess_image"
)


segment_object = _safe_import(
    ".segmentation",
    "segment_object"
)


generate_3d = _safe_import(
    ".generate3d",
    "generate_3d"
)


process_mesh = _safe_import(
    ".mesh_processing",
    "process_mesh"
)


repair_mesh = _safe_import(
    ".repair",
    "repair_mesh"
)


export_model = _safe_import(
    ".export",
    "export_model"
)



# ---------------------------------------------------------
# Export List
# ---------------------------------------------------------

__all__ = [

    "preprocess_image",

    "segment_object",

    "generate_3d",

    "process_mesh",

    "repair_mesh",

    "export_model"

]



# ---------------------------------------------------------
# Package Information
# ---------------------------------------------------------

VERSION = "1.0.0"

NAME = "3D-Miniature-AI"



def info():

    return {

        "name": NAME,

        "version": VERSION,

        "components": __all__

    }