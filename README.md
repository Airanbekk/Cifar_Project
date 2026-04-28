# Cifar_Project

This project implements a customized **ResNet-18** for CIFAR-10 classification. Through 7 iterations of optimization, the model achieved a final test accuracy of **96.40%**.

## Key Features
- **Custom Architecture:** Modified ResNet-18 (3x3 kernel, no MaxPool) for 32x32 images.
- **Advanced Training:** Uses CutMix, AutoAugment, and OneCycleLR (batch-wise updates).
- **Web UI:** Interactive interface built with **FastAPI** and **Tailwind CSS**.

## Installation & Usage

### 1. Requirements
- Miniconda / Anaconda
- PyTorch (CUDA supported)
- FastAPI, Uvicorn, Pillow

### 2. Dataset & Weights
> **Important:** The dataset and model weights (`cifar_net.pth`) are not included in this repository due to size limits.

- **To Train:** Run the training script; it will automatically download the CIFAR-10 dataset to the local folder.
- **To Run Web Server:** Ensure `cifar_net.pth` is in the root directory and execute:
```bash
python main.py
