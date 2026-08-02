"""
============================================================
3D-Miniature-AI

AI Model Downloader

Downloads:

1. SAM2 segmentation model
2. Hunyuan3D model files

Designed for:
- Google Colab
- Google Drive caching
- Avoid repeated downloads

============================================================
"""


import os
from pathlib import Path



try:

    from huggingface_hub import snapshot_download


except Exception:

    snapshot_download = None




# ==========================================================
# Paths
# ==========================================================

BASE_MODEL_DIR = Path(
    "models"
)


SAM2_DIR = (
    BASE_MODEL_DIR /
    "sam2"
)


HUNYUAN_DIR = (
    BASE_MODEL_DIR /
    "hunyuan3d"
)




# ==========================================================
# Create folders
# ==========================================================

def prepare_directories():


    SAM2_DIR.mkdir(

        parents=True,

        exist_ok=True

    )


    HUNYUAN_DIR.mkdir(

        parents=True,

        exist_ok=True

    )





# ==========================================================
# Download Hunyuan3D
# ==========================================================

def download_hunyuan3d():


    if snapshot_download is None:

        raise ImportError(
            "Install huggingface_hub first"
        )



    print(
        "Downloading Hunyuan3D model..."
    )



    snapshot_download(

        repo_id=
        "tencent/Hunyuan3D-2",


        local_dir=str(

            HUNYUAN_DIR

        ),


        local_dir_use_symlinks=False

    )



    print(
        "Hunyuan3D download complete"
    )





# ==========================================================
# Download SAM2
# ==========================================================

def download_sam2():


    if snapshot_download is None:

        raise ImportError(
            "Install huggingface_hub first"
        )



    print(
        "Downloading SAM2 model..."
    )



    snapshot_download(

        repo_id=
        "facebook/sam2-hiera-large",


        local_dir=str(

            SAM2_DIR

        ),


        local_dir_use_symlinks=False

    )


    print(
        "SAM2 download complete"
    )





# ==========================================================
# Main
# ==========================================================

def download_all():


    prepare_directories()



    download_hunyuan3d()



    download_sam2()



    print(
        "All models ready"
    )





if __name__ == "__main__":


    download_all()