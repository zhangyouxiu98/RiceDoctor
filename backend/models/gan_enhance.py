"""GAN 特征增强模型 — mock 实现。"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from loguru import logger


class GANEnhancer:
    """GAN 病害特征增强，让病斑/虫害特征更明显。

    Mock 模式: CLAHE + 对比度/锐度增强。
    Real 模式: GAN 生成器推理。
    """

    def __init__(self, model_path: str = None, mode: str = "mock"):
        self.mode = mode
        self.model_path = model_path
        if mode == "real" and model_path:
            self._load_model(model_path)
        logger.info(f"GANEnhancer initialized (mode={mode})")

    def _load_model(self, path: str):
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.load(path, map_location=self.device)
        self.model.eval()
        logger.info(f"Loaded GAN model: {path}")

    def enhance(self, image_path: str, output_dir: str = "outputs") -> str:
        """增强病害特征。

        Returns:
            增强后图像的保存路径。
        """
        img = Image.open(image_path).convert("RGB")

        if self.mode == "mock":
            result = self._mock_enhance(img)
        else:
            result = self._real_enhance(img)

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        out_path = f"{output_dir}/{stem}_gan_enhanced.png"
        result.save(out_path)
        logger.info(f"GAN enhanced image saved: {out_path}")
        return out_path

    def _mock_enhance(self, img: Image.Image) -> Image.Image:
        """模拟增强: CLAHE + 对比度提升。"""
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        # CLAHE 自适应直方图均衡化 (增强局部对比度)
        lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced_cv = cv2.merge([l, a, b])
        enhanced_cv = cv2.cvtColor(enhanced_cv, cv2.COLOR_LAB2BGR)

        # PIL 对比度 + 锐度
        enhanced_pil = Image.fromarray(cv2.cvtColor(enhanced_cv, cv2.COLOR_BGR2RGB))
        enhanced_pil = ImageEnhance.Contrast(enhanced_pil).enhance(1.5)
        enhanced_pil = ImageEnhance.Sharpness(enhanced_pil).enhance(2.0)

        return enhanced_pil

    def _real_enhance(self, img: Image.Image) -> Image.Image:
        import torch
        from backend.processing.preprocess import preprocess_gan
        input_tensor = preprocess_gan(img).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)
        output_img = output.squeeze().cpu().numpy().transpose(1, 2, 0)
        output_img = (output_img * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(output_img)
