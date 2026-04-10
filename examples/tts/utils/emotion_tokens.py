from typing import List, Tuple

# ================= 线性裁剪边界 (Crop Bounds) =================
# 根据你的散点图，剔除绝对没有数据的空白区域。
# 这样能把浪费在死区的桶省下来，均匀地分给所有真实存在的情绪，提升全局分辨率。
V_MIN, V_MAX = 0.0173, 0.9882  # 略微裁剪 Valence 边缘死区
A_MIN, A_MAX = 0.1305, 0.9350  # 大幅裁剪 Arousal 底部死区 (0.0~0.12几乎没数据)
# ==============================================================

def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _normalize_and_crop(val: float, min_val: float, max_val: float) -> float:
    """将物理值裁剪并线性映射到 0~1 的虚拟满量程空间"""
    norm_val = (val - min_val) / (max_val - min_val)
    return _clamp(norm_val)


def _denormalize(norm_val: float, min_val: float, max_val: float) -> float:
    """将虚拟 0~1 空间的值精准还原为物理真实值"""
    val = norm_val * (max_val - min_val) + min_val
    return _clamp(val)


def emotion_value_to_bin(value: float, num_bins: int) -> int:
    # 这里的 value 已经是经过 Crop & Zoom 后的 0~1 值
    value = _clamp(value)
    if num_bins <= 1:
        return 0
    bin_id = int(value * num_bins)
    return min(bin_id, num_bins - 1)


def emotion_tokens_from_values(valence: float, arousal: float, vocab_config) -> List[int]:
    num_bins = vocab_config.emotion_bins # 100
    base = vocab_config.emotion_token_start # 152000
    
    # 1. 剔除死区，线性放大有效区域
    norm_v = _normalize_and_crop(valence, V_MIN, V_MAX)
    norm_a = _normalize_and_crop(arousal, A_MIN, A_MAX)
    
    # 2. 对放大后的有效区域进行均匀分桶
    valence_bin = emotion_value_to_bin(norm_v, num_bins)
    arousal_bin = emotion_value_to_bin(norm_a, num_bins)
    
    return [base + valence_bin, base + num_bins + arousal_bin]


def emotion_values_from_tokens(tokens: List[int], vocab_config) -> Tuple[float, float]:
    num_bins = vocab_config.emotion_bins
    base = vocab_config.emotion_token_start
    
    valence_bin = tokens[0] - base
    arousal_bin = tokens[1] - base - num_bins
    
    # 1. 计算虚拟空间下的均匀值
    norm_v = (valence_bin + 0.5) / num_bins
    norm_a = (arousal_bin + 0.5) / num_bins
    
    # 2. 线性还原回真实的物理情感值
    valence = _denormalize(norm_v, V_MIN, V_MAX)
    arousal = _denormalize(norm_a, A_MIN, A_MAX)
    
    return valence, arousal


def split_emotion_tokens(tokens: List[int], vocab_config) -> Tuple[List[int], List[int]]:
    num_bins = vocab_config.emotion_bins # 100
    base = vocab_config.emotion_token_start  # 152000
    emotion_end = base + num_bins * 2  # 152200
    
    if len(tokens) >= 2 and base <= tokens[0] < base + num_bins and base + num_bins <= tokens[1] < emotion_end:
        return tokens[:2], tokens[2:]
    return [], tokens

# from typing import List, Tuple


# def _clamp(value: float) -> float:
#     return max(0.0, min(1.0, float(value)))


# def emotion_value_to_bin(value: float, num_bins: int) -> int:
#     value = _clamp(value)
#     if num_bins <= 1:
#         return 0
#     bin_id = int(value * num_bins)
#     return min(bin_id, num_bins - 1)


# def emotion_tokens_from_values(valence: float, arousal: float, vocab_config) -> List[int]:
#     num_bins = vocab_config.emotion_bins # 100
#     base = vocab_config.emotion_token_start # 152000
#     valence_bin = emotion_value_to_bin(valence, num_bins)
#     arousal_bin = emotion_value_to_bin(arousal, num_bins)
#     return [base + valence_bin, base + num_bins + arousal_bin]


# def emotion_values_from_tokens(tokens: List[int], vocab_config) -> Tuple[float, float]:
#     num_bins = vocab_config.emotion_bins
#     base = vocab_config.emotion_token_start
#     valence_bin = tokens[0] - base
#     arousal_bin = tokens[1] - base - num_bins
#     valence = (valence_bin + 0.5) / num_bins
#     arousal = (arousal_bin + 0.5) / num_bins
#     return valence, arousal


# def split_emotion_tokens(tokens: List[int], vocab_config) -> Tuple[List[int], List[int]]:
#     num_bins = vocab_config.emotion_bins # 100
#     base = vocab_config.emotion_token_start  # 152000
#     emotion_end = base + num_bins * 2  # 152200
#     if len(tokens) >= 2 and base <= tokens[0] < base + num_bins and base + num_bins <= tokens[1] < emotion_end:
#         return tokens[:2], tokens[2:]
#     return [], tokens

