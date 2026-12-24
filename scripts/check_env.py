"""Verify the Python environment for the spatial-object-relations project."""

import platform

import torch
import torchvision
from pycocotools.coco import COCO  # noqa: F401


def main() -> None:
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"torchvision: {torchvision.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print("pycocotools: OK")


if __name__ == "__main__":
    main()
