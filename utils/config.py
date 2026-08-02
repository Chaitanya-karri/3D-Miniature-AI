"""
============================================================
3D-Miniature-AI
Configuration Manager

Loads config.yaml and provides global project settings.

Features:
- YAML configuration loading
- Automatic path creation
- CUDA detection
- VRAM monitoring
- Runtime configuration access
============================================================
"""


import os
import yaml
import torch
from pathlib import Path


class ConfigManager:
    """
    Central configuration controller
    """


    def __init__(self, config_path="config.yaml"):

        self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}"
            )


        self.config = self._load_config()


        self._prepare_directories()



    # -----------------------------------------------------
    # Load YAML
    # -----------------------------------------------------

    def _load_config(self):

        with open(
            self.config_path,
            "r",
            encoding="utf-8"
        ) as file:

            return yaml.safe_load(file)



    # -----------------------------------------------------
    # Create required folders
    # -----------------------------------------------------

    def _prepare_directories(self):

        paths = self.config.get(
            "paths",
            {}
        )


        for key, value in paths.items():

            if isinstance(value, str):

                Path(value).mkdir(
                    parents=True,
                    exist_ok=True
                )



    # -----------------------------------------------------
    # Get values
    # -----------------------------------------------------

    def get(self, *keys, default=None):

        data = self.config


        try:

            for key in keys:

                data = data[key]


            return data


        except KeyError:

            return default



    # -----------------------------------------------------
    # Hardware detection
    # -----------------------------------------------------

    def device(self):

        requested = self.get(
            "device",
            "type",
            default="auto"
        )


        if requested == "cpu":

            return "cpu"


        if torch.cuda.is_available():

            return "cuda"


        return "cpu"



    # -----------------------------------------------------
    # Precision
    # -----------------------------------------------------

    def dtype(self):

        precision = self.get(
            "device",
            "precision",
            default="fp16"
        )


        if precision == "fp16":

            return torch.float16


        return torch.float32



    # -----------------------------------------------------
    # GPU Information
    # -----------------------------------------------------

    def gpu_info(self):

        if not torch.cuda.is_available():

            return {

                "available": False,

                "device": "CPU"

            }


        gpu = torch.cuda.get_device_properties(0)


        return {


            "available": True,


            "name":
                gpu.name,


            "total_memory_GB":
                round(
                    gpu.total_memory / 1024**3,
                    2
                ),


            "cuda_version":
                torch.version.cuda

        }



    # -----------------------------------------------------
    # Print Summary
    # -----------------------------------------------------

    def summary(self):

        print("="*60)

        print(
            "3D-Miniature-AI Configuration"
        )

        print("="*60)


        print(
            f"Device : {self.device()}"
        )


        print(
            f"Precision : {self.dtype()}"
        )


        print(
            "GPU:"
        )


        print(
            self.gpu_info()
        )


        print("="*60)





# ---------------------------------------------------------
# Global configuration instance
# ---------------------------------------------------------

config = ConfigManager()



if __name__ == "__main__":


    config.summary()