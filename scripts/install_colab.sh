#!/bin/bash

# ============================================================
# 3D-Miniature-AI
#
# Google Colab Installation Script
#
# Purpose:
# - Install CUDA compatible packages
# - Install Python dependencies
# - Prepare AI 3D environment
#
# ============================================================


echo "=========================================="
echo "3D-Miniature-AI Colab Setup"
echo "=========================================="


# Update system

apt update -y



# Basic tools

apt install -y \
    git \
    wget \
    unzip



echo "Installing Python packages"



# Upgrade pip

python -m pip install --upgrade pip



# Install PyTorch CUDA

pip install \
torch \
torchvision \
torchaudio \
--index-url https://download.pytorch.org/whl/cu121



# Install project requirements

pip install -r requirements.txt



# Install Hunyuan3D dependencies

pip install \
huggingface_hub \
accelerate \
diffusers \
transformers \
safetensors



# Install mesh libraries

pip install \
open3d \
trimesh \
pymeshfix \
meshio



echo "=========================================="
echo "Installation Complete"
echo "=========================================="



# GPU Test

python - <<EOF

import torch

print("--------------------------------")

print(
"CUDA Available:",
torch.cuda.is_available()
)

if torch.cuda.is_available():

    print(
    "GPU:",
    torch.cuda.get_device_name(0)
    )

print("--------------------------------")

EOF