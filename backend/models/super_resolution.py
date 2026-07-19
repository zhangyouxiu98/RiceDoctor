"""超分辨率模型 — mock 实现。"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from loguru import logger


class SuperResolver:
    """图像超分辨率。

    Mock 模式: 双三次插值 + 锐化。
    Real 模式: ESRGAN / Real-ESRGAN 推理。
    """

    def __init__(self, model_path: str = None, mode: str = "mock"):
        self.mode = mode
        self.model_path = model_path
        if mode == "real" and model_path:
            self._load_model(model_path)
        logger.info(f"SuperResolver initialized (mode={mode})")

    def _load_model(self, path: str):
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.load(path, map_location=self.device)
        self.model.eval()
        logger.info(f"Loaded SR model: {path}")

    def enhance(self, image_path: str, scale: int = 4, output_dir: str = "outputs") -> str:
        """超分放大。

        Args:
            image_path: 输入图像路径
            scale: 放大倍数 (2, 4)
            output_dir: 输出目录

        Returns:
            超分后图像的保存路径。
        """
        img = Image.open(image_path).convert("RGB")

        if self.mode == "mock":
            result = self._mock_enhance(img, scale)
        else:
            result = self._real_enhance(img, scale)

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        out_path = f"{output_dir}/{stem}_sr_{scale}x.png"
        result.save(out_path)
        logger.info(f"Super-resolved image saved: {out_path}")
        return out_path

    def _mock_enhance(self, img: Image.Image, scale: int) -> Image.Image:
        """模拟超分: 双三次插值 + 锐化。"""
        w, h = img.size
        new_size = (w * scale, h * scale)
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        upscaled = cv2.resize(img_cv, new_size, interpolation=cv2.INTER_CUBIC)

        # 锐化
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]])
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        return Image.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))

    def _real_enhance(self, img: Image.Image, scale: int) -> Image.Image:
        import torch
        from backend.processing.preprocess import preprocess_super_resolution
        input_tensor = preprocess_super_resolution(img).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)
        output_img = output.squeeze().cpu().numpy().transpose(1, 2, 0)
        output_img = (output_img * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(output_img)
