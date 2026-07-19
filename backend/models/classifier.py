"""病害分类模型 — mock 实现，替换为真实 ONNX/Torch 模型时改此类即可。"""

from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image
from loguru import logger


class DiseaseClassifier:
    """水稻病害分类器。

    Mock 模式: 统计图像颜色分布模拟分类。
    Real 模式: 加载 ONNX 模型推理。
    """

    CLASS_NAMES = ["健康", "黑矮病", "白叶枯", "二化螟", "倒伏"]

    def __init__(self, model_path: str = None, mode: str = "mock"):
        self.mode = mode
        self.model_path = model_path
        if mode == "real" and model_path:
            self._load_model(model_path)
        logger.info(f"Classifier initialized (mode={mode})")

    def _load_model(self, path: str):
        """加载真实模型 (ONNX Runtime)。"""
        import onnxruntime as ort
        self.session = ort.InferenceSession(path)
        logger.info(f"Loaded ONNX model: {path}")

    def predict(self, image_path: str) -> Dict:
        """预测病害类型。

        Returns:
            {"disease": "白叶枯", "confidence": 0.94, "all_scores": {...}}
        """
        img = Image.open(image_path).convert("RGB")

        if self.mode == "mock":
            return self._mock_predict(img)
        else:
            return self._real_predict(img)

    def _mock_predict(self, img: Image.Image) -> Dict:
        """模拟预测: 根据图像颜色特征判断是否为水稻田并分类。

        实际项目中替换为真实模型推理。
        """
        arr = np.array(img.resize((256, 256)))

        # 统计颜色特征
        mean_r = arr[:, :, 0].mean()
        mean_g = arr[:, :, 1].mean()
        mean_b = arr[:, :, 2].mean()
        green_ratio = mean_g / (mean_r + mean_b + 1)

        # ---- 首先判断是否为水稻田图像 ----
        # 水稻田特征: 绿色占比高(green_ratio > 0.7)、红蓝通道较低
        # 非水稻田: 绿色太少、或颜色分布与植被不匹配
        is_vegetation = green_ratio > 0.75
        not_rice_field = (
            green_ratio < 0.55 or            # 几乎没有绿色 → 不是稻田
            (mean_r > 160 and mean_g < 80) or # 大量红色且少绿 → 车辆/建筑
            (mean_b > 160 and mean_g < 80) or # 大量蓝色且少绿 → 天空/水体
            (mean_r > 140 and mean_b > 140 and mean_g < 90) # 紫色/粉色 → 非植被
        )

        if not_rice_field:
            logger.info(f"Mock classify: 非水稻田图像 (green_ratio={green_ratio:.2f}, RGB=({mean_r:.0f},{mean_g:.0f},{mean_b:.0f}))")
            return {
                "disease": "非水稻田图像",
                "confidence": 0.95,
                "all_scores": {},
                "error": ("这张图像看起来不是水稻田。"
                         f"绿色占比仅 {green_ratio:.0%}，"
                         "请上传无人机拍摄的水稻田图像。"
                         "如果你上传的是其他照片，我也可以陪你聊聊这张图。"),
            }

        # ---- 基于绿色占比模拟判断 ----
        if green_ratio > 1.2:  # 很绿 → 健康
            disease = "健康"
            confidence = 0.75 + np.random.uniform(0, 0.2)
        elif mean_r > 140 and mean_g < 120:  # 偏红褐 → 可能有病害
            idx = np.random.choice([1, 2, 3])
            disease = self.CLASS_NAMES[idx]
            confidence = 0.70 + np.random.uniform(0, 0.2)
        elif mean_b > 130:  # 偏暗
            disease = "倒伏"
            confidence = 0.65 + np.random.uniform(0, 0.25)
        else:
            idx = np.random.choice([1, 2, 3])
            disease = self.CLASS_NAMES[idx]
            confidence = 0.68 + np.random.uniform(0, 0.22)

        # 生成所有类别的模拟分数
        scores = {name: np.random.uniform(0, 0.3) for name in self.CLASS_NAMES}
        scores[disease] = confidence

        logger.info(f"Mock classify: {disease} ({confidence:.2f})")
        return {
            "disease": disease,
            "confidence": round(confidence, 4),
            "all_scores": {k: round(v, 4) for k, v in scores.items()},
            "error": None,
        }

    def _real_predict(self, img: Image.Image) -> Dict:
        """ONNX 模型推理。"""
        from backend.processing.preprocess import preprocess_image
        input_tensor = preprocess_image(img, target_size=(512, 512))
        outputs = self.session.run(None, {"input": input_tensor})
        probs = outputs[0][0]
        idx = int(np.argmax(probs))
        return {
            "disease": self.CLASS_NAMES[idx],
            "confidence": round(float(probs[idx]), 4),
            "all_scores": {
                self.CLASS_NAMES[i]: round(float(probs[i]), 4)
                for i in range(len(self.CLASS_NAMES))
            },
        }
