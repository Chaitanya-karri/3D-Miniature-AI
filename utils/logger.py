"""
============================================================
3D-Miniature-AI
Advanced Logger System

Features:
- Console logging
- File logging
- Pipeline step tracking
- Error reporting
- Runtime measurement
- GPU information logging
============================================================
"""


import os
import time
import logging
from pathlib import Path
from datetime import datetime


# ---------------------------------------------------------
# Logger Setup
# ---------------------------------------------------------

class PipelineLogger:


    def __init__(
        self,
        name="3D-Miniature-AI",
        log_file="output/pipeline.log",
        level="INFO"
    ):


        self.name = name

        self.log_file = Path(log_file)


        self.log_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        self.logger = logging.getLogger(
            name
        )


        self.logger.setLevel(
            getattr(
                logging,
                level.upper(),
                logging.INFO
            )
        )


        # Avoid duplicate handlers
        if not self.logger.handlers:


            # Console Handler

            console = logging.StreamHandler()


            console_formatter = logging.Formatter(

                "%(asctime)s | %(levelname)s | %(message)s",

                datefmt="%H:%M:%S"

            )


            console.setFormatter(
                console_formatter
            )



            # File Handler

            file_handler = logging.FileHandler(
                self.log_file,
                encoding="utf-8"
            )


            file_formatter = logging.Formatter(

                "%(asctime)s | %(levelname)s | %(message)s"

            )


            file_handler.setFormatter(
                file_formatter
            )


            self.logger.addHandler(
                console
            )


            self.logger.addHandler(
                file_handler
            )


        self.start_time = None




    # -----------------------------------------------------
    # Basic logs
    # -----------------------------------------------------

    def info(self,message):

        self.logger.info(message)



    def warning(self,message):

        self.logger.warning(message)



    def error(self,message):

        self.logger.error(message)



    def debug(self,message):

        self.logger.debug(message)




    # -----------------------------------------------------
    # Pipeline tracking
    # -----------------------------------------------------

    def start_step(self,step):

        self.start_time = time.time()


        self.info(
            f"[START] {step}"
        )



    def end_step(self,step):

        if self.start_time:


            duration = (
                time.time()
                -
                self.start_time
            )


            self.info(
                f"[DONE] {step} "
                f"({duration:.2f}s)"
            )


        else:


            self.info(
                f"[DONE] {step}"
            )




    # -----------------------------------------------------
    # System Information
    # -----------------------------------------------------

    def system_info(self):

        try:

            import torch


            if torch.cuda.is_available():


                gpu = torch.cuda.get_device_properties(0)


                self.info(
                    "GPU Information:"
                )


                self.info(
                    f"GPU Name: {gpu.name}"
                )


                self.info(
                    f"VRAM: "
                    f"{gpu.total_memory/1024**3:.2f} GB"
                )


            else:


                self.info(
                    "Running on CPU"
                )


        except Exception as e:


            self.warning(
                f"GPU detection failed: {e}"
            )



    # -----------------------------------------------------
    # Exception Logger
    # -----------------------------------------------------

    def exception(
        self,
        error
    ):


        self.logger.exception(
            error
        )



    # -----------------------------------------------------
    # Pipeline Header
    # -----------------------------------------------------

    def header(self):


        self.info(
            "="*60
        )


        self.info(
            "3D-Miniature-AI Pipeline Started"
        )


        self.info(
            datetime.now()
            .strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )


        self.info(
            "="*60
        )





# ---------------------------------------------------------
# Global Logger
# ---------------------------------------------------------

logger = PipelineLogger()



if __name__ == "__main__":

    logger.header()

    logger.system_info()

    logger.start_step(
        "Logger Test"
    )

    import time
    time.sleep(1)

    logger.end_step(
        "Logger Test"
    )