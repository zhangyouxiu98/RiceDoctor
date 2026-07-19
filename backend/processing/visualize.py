"""可视化：生成标注图、对比图。"""

from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

# 设置中文字体
try:
    matplotlib.font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
except Exception:
    pass
plt.rcParams["axes.unicode_minus"] = False


def create_result_montage(
    original_path: str,
    mask_paths: list,
    sr_path: str = None,
    gan_path: str = None,
    classification: dict = None,
    output_dir: str = "outputs",
) -> str:
    """生成综合分析结果图：原图 | 分割 | 超分 | GAN 增强。

    Returns:
        结果图的保存路径。
    """
    n_cols = 1 + len(mask_paths) + (1 if sr_path else 0) + (1 if gan_path else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    col = 0

    # 原图
    original = cv2.cvtColor(cv2.imread(str(original_path)), cv2.COLOR_BGR2RGB)
    axes[col].imshow(original)
    title = "原图"
    if classification:
        title += f"\n{classification.get('disease', '?')} ({classification.get('confidence', 0):.0%})"
    axes[col].set_title(title, fontsize=10)
    axes[col].axis("off")
    col += 1

    # 分割结果
    for mp in mask_paths:
        mask = cv2.cvtColor(cv2.imread(str(mp)), cv2.COLOR_BGR2RGB)
        axes[col].imshow(mask)
        axes[col].set_title(f"分割: {Path(mp).stem[:20]}", fontsize=9)
        axes[col].axis("off")
        col += 1

    # 超分
    if sr_path:
        sr = cv2.cvtColor(cv2.imread(str(sr_path)), cv2.COLOR_BGR2RGB)
        axes[col].imshow(sr)
        axes[col].set_title("超分辨率", fontsize=9)
        axes[col].axis("off")
        col += 1

    # GAN 增强
    if gan_path:
        gan = cv2.cvtColor(cv2.imread(str(gan_path)), cv2.COLOR_BGR2RGB)
        axes[col].imshow(gan)
        axes[col].set_title("GAN 增强", fontsize=9)
        axes[col].axis("off")
        col += 1

    plt.tight_layout()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(original_path).stem
    out_path = f"{output_dir}/{stem}_result_montage.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0B0F19")
    plt.close(fig)
    logger.info(f"Result montage saved: {out_path}")
    return out_path


def create_comparison(before_path: str, after_path: str, title: str, output_dir: str = "outputs") -> str:
    """生成前后对比图。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    before = cv2.cvtColor(cv2.imread(str(before_path)), cv2.COLOR_BGR2RGB)
    after = cv2.cvtColor(cv2.imread(str(after_path)), cv2.COLOR_BGR2RGB)

    ax1.imshow(before)
    ax1.set_title("处理前", fontsize=12)
    ax1.axis("off")

    ax2.imshow(after)
    ax2.set_title("处理后", fontsize=12)
    ax2.axis("off")

    fig.suptitle(title, fontsize=14)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(before_path).stem
    out_path = f"{output_dir}/{stem}_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
