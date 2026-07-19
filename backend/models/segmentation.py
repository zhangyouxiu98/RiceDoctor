"""语义分割模型 — mock 实现，生成伪彩色 mask 供管线演示。"""

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from loguru import logger


class DiseaseSegmenter:
    """病害语义分割器。

    Mock 模式: 用传统图像处理方法生成演示 mask。
    Real 模式: 加载 PyTorch 模型推理。
    """

    # 病害类型 → 伪彩色 (BGR)
    DISEASE_COLORS = {
        "黑矮病": (0, 0, 255),       # 红色
        "白叶枯": (255, 255, 0),     # 青色
        "二化螟": (0, 255, 255),     # 黄色
        "倒伏":   (255, 0, 0),       # 蓝色
    }

    def __init__(self, disease_type: str, model_path: str = None, mode: str = "mock"):
        self.disease_type = disease_type
        self.mode = mode
        self.model_path = model_path
        self.color = self.DISEASE_COLORS.get(disease_type, (0, 0, 255))
        if mode == "real" and model_path:
            self._load_model(model_path)
        logger.info(f"Segmenter [{disease_type}] initialized (mode={mode})")

    def _load_model(self, path: str):
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.load(path, map_location=self.device)
        self.model.eval()
        logger.info(f"Loaded PyTorch model: {path}")

    def predict(self, image_path: str, output_dir: str = "outputs") -> str:
        """对图像进行语义分割。

        Returns:
            mask 图像的保存路径。
        """
        img = Image.open(image_path).convert("RGB")
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        if self.mode == "mock":
            mask = self._mock_predict(img_cv)
        else:
            mask = self._real_predict(img)

        # 保存 mask
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        mask_path = f"{output_dir}/{stem}_mask_{self.disease_type}.png"
        cv2.imwrite(mask_path, mask)
        logger.info(f"Segmentation mask saved: {mask_path}")

        # 同时保存叠加图
        overlay_path = f"{output_dir}/{stem}_overlay_{self.disease_type}.png"
        self._create_overlay(img_cv, mask, overlay_path)
        logger.info(f"Overlay saved: {overlay_path}")

        return mask_path

    def _mock_predict(self, img: np.ndarray) -> np.ndarray:
        """模拟分割: 用颜色阈值 + 形态学操作生成演示区域。

        实际项目替换为真实模型。
        """
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # 转 HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 根据不同病害类型使用不同阈值策略
        if self.disease_type == "白叶枯":
            # 白叶枯: 偏白/黄色枯萎区域
            lower = np.array([15, 40, 100])
            upper = np.array([45, 255, 255])
        elif self.disease_type == "黑矮病":
            # 黑矮病: 暗绿色/褐色矮化区域
            lower = np.array([10, 30, 30])
            upper = np.array([50, 200, 150])
        elif self.disease_type == "二化螟":
            # 二化螟: 枯黄色蛀茎区域
            lower = np.array([10, 50, 80])
            upper = np.array([35, 255, 230])
        elif self.disease_type == "倒伏":
            # 倒伏: 纹理变化，用边缘检测模拟
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            kernel = np.ones((15, 15), np.uint8)
            mask = cv2.dilate(edges, kernel, iterations=2)
            mask = cv2.erode(mask, kernel, iterations=1)
        else:
            # 默认
            lower = np.array([15, 30, 60])
            upper = np.array([50, 255, 230])

        if self.disease_type != "倒伏":
            binary = cv2.inRange(hsv, lower, upper)
            kernel = np.ones((7, 7), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            mask = binary

        # 生成彩色 mask
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        color_mask[mask > 0] = self.color

        return color_mask

    def _real_predict(self, img: Image.Image) -> np.ndarray:
        """PyTorch 模型推理。"""
        import torch
        from backend.processing.preprocess import preprocess_segmentation

        input_tensor = preprocess_segmentation(img).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)
        mask_arr = output.argmax(1).squeeze().cpu().numpy().astype(np.uint8)
        mask_arr = (mask_arr * 255).astype(np.uint8)

        color_mask = np.zeros((mask_arr.shape[0], mask_arr.shape[1], 3), dtype=np.uint8)
        color_mask[mask_arr > 0] = self.color
        return color_mask

    def _create_overlay(self, img: np.ndarray, mask: np.ndarray, save_path: str):
        """生成原图 + mask 叠加图。"""
        alpha = 0.4
        overlay = cv2.addWeighted(img, 1 - alpha, mask, alpha, 0)
        cv2.imwrite(save_path, overlay)
