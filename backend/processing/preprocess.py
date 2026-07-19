"""图像预处理：缩放、归一化、转 tensor。"""

import numpy as np
from PIL import Image


def preprocess_image(img: Image.Image, target_size: tuple = (512, 512)) -> np.ndarray:
    """分类模型预处理: resize → normalize → to NCHW."""
    img = img.resize(target_size, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    arr = arr.transpose(2, 0, 1)  # HWC → CHW
    return np.expand_dims(arr, 0)  # (1, C, H, W)


def preprocess_segmentation(img: Image.Image, target_size: tuple = (512, 512)):
    """分割模型预处理: resize → normalize → to tensor."""
    import torch
    img = img.resize(target_size, Image.BILINEAR).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
    return tensor.unsqueeze(0)


def preprocess_super_resolution(img: Image.Image, target_size: tuple = (128, 128)):
    """超分模型预处理: 缩小到低分辨率 → normalize → to tensor."""
    import torch
    w, h = img.size
    lr = img.resize((w // 4, h // 4), Image.BICUBIC)
    arr = np.array(lr, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
    return tensor.unsqueeze(0)


def preprocess_gan(img: Image.Image, target_size: tuple = (512, 512)):
    """GAN 模型预处理: resize → normalize → to tensor."""
    import torch
    img = img.resize(target_size, Image.BILINEAR).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # [-1, 1]
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
    return tensor.unsqueeze(0)
