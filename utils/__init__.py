"""
============================================================
3D-Miniature-AI Utility Package

Common utilities:

- Configuration management
- Logging system
- Future helper tools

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
# Load Utilities
# ---------------------------------------------------------

config = _safe_import(
    ".config",
    "config"
)


logger_instance = _safe_import(
    ".logger",
    "logger"
)



# ---------------------------------------------------------
# Export
# ---------------------------------------------------------

__all__ = [

    "config",

    "logger_instance"

]



# ---------------------------------------------------------
# Package Information
# ---------------------------------------------------------

NAME = "3D-Miniature-AI Utilities"

VERSION = "1.0.0"



def info():

    return {

        "name": NAME,

        "version": VERSION,

        "utilities": __all__

    }