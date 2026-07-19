"""Rice Doctor Agent — LangChain 工具定义。

每个 CV 模型包装为一个 @tool，Agent 自主决定调用哪些。
"""

from pathlib import Path

import yaml
from langchain_core.tools import tool
from loguru import logger

# ---- 全局模型实例（延迟初始化） ----
_instances = {}


def _get_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_instance(key: str, factory, *args):
    """单例工厂。"""
    cfg = _get_config()
    mode = cfg["models"]["mode"]
    if key not in _instances:
        logger.info(f"Creating [{key}] (mode={mode})")
        _instances[key] = factory(*args, mode=mode)
    return _instances[key]


# ====================================================================
# 工具 1: 病害分类
# ====================================================================

@tool
def classify_disease(image_path: str) -> dict:
    """对无人机拍摄的水稻田图像进行病害分类。

    输入一张图像路径，返回该图像的病害类型和置信度。
    必须先调用此工具确定病害类型，再决定后续用哪个分割模型。

    Args:
        image_path: 水稻田图像的文件路径

    Returns:
        {"disease": "白叶枯"|"黑矮病"|"二化螟"|"倒伏"|"健康",
         "confidence": 0.94,
         "all_scores": {"健康": 0.02, "黑矮病": 0.01, ...}}
    """
    from backend.models.classifier import DiseaseClassifier
    cfg = _get_config()
    model_path = cfg["models"]["classifier"]
    classifier = _get_instance(
        "classifier", DiseaseClassifier, model_path
    )
    return classifier.predict(image_path)


# ====================================================================
# 工具 2-5: 各病害的语义分割
# ====================================================================

def _segment(disease_name: str, image_path: str) -> str:
    """通用分割工具实现。"""
    from backend.models.segmentation import DiseaseSegmenter
    cfg = _get_config()
    model_key = {
        "黑矮病": "seg_black_dwarf",
        "白叶枯": "seg_bacterial_blight",
        "二化螟": "seg_stem_borer",
        "倒伏": "seg_stem_borer",  # 用同一模型
    }
    model_path = cfg["models"].get(model_key.get(disease_name, ""))
    segmenter = _get_instance(
        f"segmenter_{disease_name}", DiseaseSegmenter, disease_name, model_path
    )
    return segmenter.predict(image_path, output_dir="outputs")


@tool
def segment_black_dwarf(image_path: str) -> str:
    """对水稻黑矮病进行语义分割。输入图像路径，返回分割 mask 保存路径。

    适用条件: classify_disease 返回 "黑矮病" 时才调用。
    """
    return _segment("黑矮病", image_path)


@tool
def segment_bacterial_blight(image_path: str) -> str:
    """对水稻白叶枯病进行语义分割。输入图像路径，返回分割 mask 保存路径。

    适用条件: classify_disease 返回 "白叶枯" 时才调用。
    """
    return _segment("白叶枯", image_path)


@tool
def segment_stem_borer(image_path: str) -> str:
    """对水稻二化螟进行语义分割。输入图像路径，返回分割 mask 保存路径。

    适用条件: classify_disease 返回 "二化螟" 时才调用。
    """
    return _segment("二化螟", image_path)


@tool
def detect_lodging(image_path: str) -> str:
    """对水稻倒伏区域进行检测分割。输入图像路径，返回分割 mask 保存路径。

    适用条件: classify_disease 返回 "倒伏" 时才调用。
    """
    return _segment("倒伏", image_path)


# ====================================================================
# 工具 6: 超分辨率
# ====================================================================

@tool
def super_resolve(image_path: str, scale: int = 4) -> str:
    """对无人机图像进行超分辨率重建，使图像更清晰。

    通常在分割之前调用，以提高分割精度。
    支持的放大倍数: 2, 4

    Args:
        image_path: 输入图像路径
        scale: 放大倍数 (默认 4)

    Returns:
        超分后图像保存路径
    """
    from backend.models.super_resolution import SuperResolver
    cfg = _get_config()
    model_path = cfg["models"]["super_resolution"]
    sr = _get_instance("super_resolver", SuperResolver, model_path)
    return sr.enhance(image_path, scale=scale, output_dir="outputs")


# ====================================================================
# 工具 7: GAN 特征增强
# ====================================================================

@tool
def gan_enhance_features(image_path: str) -> str:
    """使用 GAN 增强图像中的病害特征，让病斑/虫害区域更明显。

    Args:
        image_path: 输入图像路径

    Returns:
        增强后图像保存路径
    """
    from backend.models.gan_enhance import GANEnhancer
    cfg = _get_config()
    model_path = cfg["models"]["gan_enhance"]
    gan = _get_instance("gan_enhancer", GANEnhancer, model_path)
    return gan.enhance(image_path, output_dir="outputs")


# ====================================================================
# 工具 8: 病害面积计算
# ====================================================================

@tool
def calculate_disease_area(mask_path: str, altitude_m: float = 25.0) -> dict:
    """根据分割 mask 和无人机飞行高度，计算实际病害面积。

    Args:
        mask_path: 分割 mask 图像路径
        altitude_m: 无人机飞行高度（米），可选 25, 50, 100

    Returns:
        {"area_m2": 23.5, "pixel_count": 15000, "coverage_pct": 12.3, "severity": "重度"}
    """
    from backend.processing.postprocess import calculate_disease_area, severity_level
    result = calculate_disease_area(mask_path, altitude_m=altitude_m)
    result["severity"] = severity_level(result["coverage_pct"])
    return result


# ====================================================================
# 工具 9: 结果可视化
# ====================================================================

@tool
def create_visual_report(
    original_path: str,
    mask_paths: list = None,
    sr_path: str = None,
    gan_path: str = None,
    classification: dict = None,
) -> str:
    """生成综合分析结果图，将原图、分割 mask、超分、GAN 增强拼接在一起。

    Args:
        original_path: 原始图像路径
        mask_paths: 分割 mask 路径列表
        sr_path: 超分结果路径 (可选)
        gan_path: GAN 增强结果路径 (可选)
        classification: 分类结果 dict (可选)

    Returns:
        结果图保存路径
    """
    from backend.processing.visualize import create_result_montage
    return create_result_montage(
        original_path=original_path,
        mask_paths=mask_paths or [],
        sr_path=sr_path,
        gan_path=gan_path,
        classification=classification,
        output_dir="outputs",
    )


# ====================================================================
# 工具列表汇总
# ====================================================================

ALL_TOOLS = [
    classify_disease,
    segment_black_dwarf,
    segment_bacterial_blight,
    segment_stem_borer,
    detect_lodging,
    super_resolve,
    gan_enhance_features,
    calculate_disease_area,
    create_visual_report,
]
