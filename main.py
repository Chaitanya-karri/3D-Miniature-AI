"""
============================================================
3D-Miniature-AI

Main Pipeline Controller

Complete Flow:

Input Image
      |
      ▼
Preprocessing
      |
      ▼
Segmentation
      |
      ▼
Hunyuan3D Generation
      |
      ▼
Mesh Processing
      |
      ▼
Mesh Repair
      |
      ▼
Final Export

Run:

python main.py

============================================================
"""


import os
import glob
import time



from utils import logger, config


from pipeline import (

    preprocess_image,

    segment_object,

    generate_3d,

    process_mesh,

    repair_mesh,

    export_model

)





# ==========================================================
# Find Input Image
# ==========================================================

def find_input_image():


    input_dir = config.get(

        "paths",

        "input_dir",

        default="input"

    )



    extensions = [

        "*.jpg",

        "*.jpeg",

        "*.png",

        "*.webp"

    ]



    images = []



    for ext in extensions:


        images.extend(

            glob.glob(

                os.path.join(

                    input_dir,

                    ext

                )

            )

        )



    if len(images)==0:


        raise FileNotFoundError(

            "No image found in input folder"

        )


    return images[0]






# ==========================================================
# Main Pipeline
# ==========================================================

def run_pipeline():



    logger.header()


    logger.system_info()



    start = time.time()



    # ------------------------------------------------------

    image = find_input_image()



    logger.info(

        f"Input image: {image}"

    )



    # ------------------------------------------------------
    # Step 1
    # ------------------------------------------------------


    preprocessed = preprocess_image(

        image,

        "output/preprocessed.png"

    )



    # ------------------------------------------------------
    # Step 2
    # ------------------------------------------------------


    segmented = segment_object(

        preprocessed,

        "output/segmented.png"

    )



    # ------------------------------------------------------
    # Step 3
    # ------------------------------------------------------


    generated = generate_3d(

        segmented,

        "output/generated.glb"

    )



    # ------------------------------------------------------
    # Step 4
    # ------------------------------------------------------


    processed = process_mesh(

        generated,

        "output/processed.glb"

    )



    # ------------------------------------------------------
    # Step 5
    # ------------------------------------------------------


    repaired = repair_mesh(

        processed,

        "output/repaired.glb"

    )



    # ------------------------------------------------------
    # Step 6
    # ------------------------------------------------------


    exports = export_model(

        repaired,

        "output",

        "miniature"

    )



    total = time.time()-start



    logger.info(

        "="*60

    )


    logger.info(

        "PIPELINE COMPLETED SUCCESSFULLY"

    )


    logger.info(

        f"Total Time: {total:.2f}s"

    )


    logger.info(

        f"Files: {exports}"

    )


    logger.info(

        "="*60

    )



    return exports





# ==========================================================
# Entry Point
# ==========================================================

if __name__ == "__main__":


    try:


        run_pipeline()



    except Exception as error:


        logger.exception(

            error

        )


        raise