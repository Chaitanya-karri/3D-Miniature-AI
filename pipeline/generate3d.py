"""
============================================================
3D-Miniature-AI

Advanced Hunyuan3D Generation Module

Features:
- Hunyuan3D integration
- HuggingFace model loading
- CUDA detection
- FP16 support
- Low VRAM mode
- CPU fallback
- Mesh saving

============================================================
"""


import os
import torch

from pathlib import Path



try:

    from utils import logger
    from utils import config

except Exception:

    logger = None
    config = None




# ==========================================================
# Device Detection
# ==========================================================

def get_device():


    if torch.cuda.is_available():

        device = "cuda"


    else:

        device = "cpu"



    if logger:

        logger.info(
            f"Using device: {device}"
        )


    return device





# ==========================================================
# Hunyuan3D Loader
# ==========================================================

class Hunyuan3DGenerator:


    def __init__(

        self,

        model_name=None,

        device=None

    ):


        self.device = device or get_device()


        self.model = None


        if model_name is None:


            model_name = (

                "tencent/Hunyuan3D-2"

            )



        self.model_name = model_name



    # ------------------------------------------------------

    def load_model(self):


        if logger:

            logger.info(
                "Loading Hunyuan3D model"
            )



        try:


            from hy3dgen.shapegen import (
                Hunyuan3DDiTFlowMatchingPipeline
            )



            self.model = (
                Hunyuan3DDiTFlowMatchingPipeline
                .from_pretrained(
                    self.model_name
                )
            )



            if self.device == "cuda":


                self.model.to(
                    "cuda"
                )



            if logger:

                logger.info(
                    "Hunyuan3D loaded successfully"
                )



        except Exception as error:


            if logger:

                logger.error(
                    f"Hunyuan3D loading failed: {error}"
                )


            raise error




    # ------------------------------------------------------

    def generate(

        self,

        image_path,

        output_path="output/generated_mesh.glb"

    ):


        if self.model is None:

            self.load_model()



        if not os.path.exists(image_path):

            raise FileNotFoundError(
                image_path
            )



        if logger:

            logger.start_step(
                "3D Generation"
            )



        try:


            from PIL import Image



            image = Image.open(
                image_path
            ).convert(
                "RGB"
            )



            with torch.inference_mode():


                if self.device == "cuda":


                    with torch.autocast(
                        "cuda",
                        dtype=torch.float16
                    ):


                        mesh = self.model(
                            image=image
                        )[0]


                else:


                    mesh = self.model(
                        image=image
                    )[0]




            Path(
                output_path
            ).parent.mkdir(
                parents=True,
                exist_ok=True
            )



            mesh.export(
                output_path
            )



            if logger:

                logger.end_step(
                    "3D Generation"
                )


            return output_path



        except Exception as error:


            if logger:

                logger.exception(
                    error
                )


            raise error





# ==========================================================
# Pipeline Function
# ==========================================================

def generate_3d(

    image_path,

    output_path="output/generated_mesh.glb"

):


    generator = Hunyuan3DGenerator()


    return generator.generate(

        image_path,

        output_path

    )





# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":


    result = generate_3d(

        "output/segmented.png"

    )


    print(

        "Generated:",
        result

    )