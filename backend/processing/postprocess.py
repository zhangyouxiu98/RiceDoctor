"""后处理：mask → 面积计算、严重程度评估。"""

from pathlib import Path

import cv2
import numpy as np
from loguru import logger


def calculate_disease_area(
    mask_path: str,
    image_shape: tuple = None,
    altitude_m: float = 25.0,
    gsd_cm: float = None,
) -> dict:
    """根据分割 mask 和飞行高度计算实际病害面积。

    Args:
        mask_path: 分割 mask 图像路径
        image_shape: 原始图像 (H, W)
        altitude_m: 无人机飞行高度 (米)
        gsd_cm: 地面采样距离 (cm/pixel)，自动根据高度估算

    Returns:
        {"area_m2": 23.5, "pixel_count": 15000, "coverage_pct": 12.3}
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        logger.error(f"Cannot read mask: {mask_path}")
        return {"area_m2": 0, "pixel_count": 0, "coverage_pct": 0}

    # 统计病害像素
    disease_pixels = np.count_nonzero(mask)
    total_pixels = mask.size

    # 估算 GSD (地面采样距离)
    # 典型: 25m 高度 → ~0.5 cm/pixel, 50m → ~1.0 cm/pixel, 100m → ~2.0 cm/pixel
    if gsd_cm is None:
        gsd_cm = altitude_m * 0.02  # 粗略估算

    # 计算实际面积
    pixel_area_cm2 = (gsd_cm / 100) ** 2  # 每像素面积 (m²)
    disease_area_m2 = disease_pixels * pixel_area_cm2
    coverage_pct = (disease_pixels / total_pixels) * 100 if total_pixels > 0 else 0

    result = {
        "area_m2": round(disease_area_m2, 2),
        "pixel_count": int(disease_pixels),
        "coverage_pct": round(coverage_pct, 2),
    }
    logger.info(f"Disease area: {disease_area_m2:.2f} m² ({coverage_pct:.1f}%)")
    return result


def severity_level(coverage_pct: float) -> str:
    """根据覆盖率评估严重程度。"""
    if coverage_pct < 1:
        return "轻度"
    elif coverage_pct < 5:
        return "中度"
    elif coverage_pct < 15:
        return "重度"
    else:
        return "极重度"
