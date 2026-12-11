"""图像增强（cam_augmentation_args）的行为测试。

背景：基础的 vision 增强只有 旋转 / 随机裁剪 / 颜色抖动 三样；在此之上还有
光度组概率 / 高斯模糊 / 传感器噪声 / 腕部旋转豁免 / 跨相机一致性 / 相机级开关
这批可选参数。本文件覆盖这批参数。

⚠️ **这批参数的默认值刻意保持原有行为**（如 `rotate_wrist_exempt`、
`cross_camera_consistent_aug`），目的是让**任何不写这些 key 的现有 yaml 行为零改变**
——默认值一动就会破坏已有配置的复现。`test_backward_compat_*` 就是钉这条的。

⚠️ 增强使用显式 seed，而不是 torch 全局 RNG 的冻结/恢复；测试目标是**语义正确**
（同样的增强、同样的概率语义），不是与其它实现 bit-exact。
"""

import numpy as np
import pytest
import torch
from PIL import Image

from x2robot_dataset_v2.processors.vision.transforms import GaussianNoisePIL
from x2robot_dataset_v2.processors.vision.video_vision_processor import (
    VideoVisionProcessor,
)

# 开启全部增强项的一组参数
REF_AUG = {
    "rotation_degrees": 2.5,
    "random_resized_crop_scale": [0.8, 1.0],
    "random_resized_crop_relative_ratio": [0.9, 1.1],
    "color_jitter_brightness": 0.3,
    "color_jitter_contrast": 0.3,
    "color_jitter_saturation": 0.3,
    "color_jitter_hue": 0.05,
    "photometric_jitter_prob": 0.9,
    "luminance_jitter_prob": 1.0,
    "chroma_jitter_prob": 1.0,
    "gaussian_blur_prob": 0.4,
    "gaussian_blur_kernel_size": 5,
    "gaussian_blur_sigma": [0.1, 1.5],
    "gaussian_noise_prob": 0.2,
    "gaussian_noise_sigma": [0.0, 0.05],
    "rotate_wrist_exempt": True,
    "temporal_consistent_aug": True,
    "cross_camera_consistent_aug": False,
}

BASIC_AUG = {
    "rotation_degrees": 2.5,
    "random_resized_crop_scale": [0.8, 1.0],
    "random_resized_crop_relative_ratio": [0.9, 1.1],
    "color_jitter_brightness": 0.3,
    "color_jitter_contrast": 0.3,
    "color_jitter_saturation": 0.3,
    "color_jitter_hue": 0.05,
}


def _proc(aug=None, cam_list=None):
    return VideoVisionProcessor(
        resolution={"face_view": 448, "left_wrist_view": 448},
        cam_augmentation_args=aug,
        cam_augmentation_list=cam_list,
    )


def _chain(transform):
    """把 _SeededCompose / T.Compose 摊平成算子类名列表。"""
    inner = getattr(transform, "_transforms", transform)
    return [type(t).__name__ for t in inner.transforms]


# ══════════════════════════════════════════════════════════════════════
# 向后兼容：不写新 key 的既有 yaml，行为必须一字不变
# ══════════════════════════════════════════════════════════════════════

def test_backward_compat_basic_aug_chain_unchanged():
    """只给老的 7 个参数 → 必须还是 旋转 + 裁剪 + **单个** ColorJitter，没有模糊/噪声。

    ⚠️ 这里的 **单个** 是重点：torchvision 的 ColorJitter 在**一次调用内**以随机顺序
    应用它的四个操作，所以拆成「光度组 + 色度组」两个 ColorJitter **既改语义也改随机数
    消耗**，不是无害重构。只有调用方显式写了概率 key 才走分组（见下面的 opt-in 测试）。
    """
    t = _proc(BASIC_AUG)._build_transform(448, 448, is_train=True, cam_type="face_view")
    assert _chain(t) == ["RandomRotation", "RandomResizedCrop", "ColorJitter"]


def test_photometric_groups_are_opt_in_only():
    """不写任何概率 key → 单个 ColorJitter；写了(哪怕=1.0) → 分成光度/色度两组。"""
    legacy = _proc(BASIC_AUG)._build_transform(448, 448, True, cam_type="face_view")
    assert _chain(legacy).count("ColorJitter") == 1

    for key in ("photometric_jitter_prob", "luminance_jitter_prob", "chroma_jitter_prob"):
        opted = _proc({**BASIC_AUG, key: 1.0})._build_transform(
            448, 448, True, cam_type="face_view"
        )
        assert _chain(opted).count("ColorJitter") == 2, f"{key} 应触发分组语义"


def test_backward_compat_wrist_still_rotated_by_default():
    """rotate_wrist_exempt 默认 False → 腕部相机照常旋转。

    这条默认值是**有意**固定的：改默认值会静默改变所有现有配置的行为。
    """
    t = _proc(BASIC_AUG)._build_transform(
        448, 448, is_train=True, cam_type="left_wrist_view"
    )
    assert "RandomRotation" in _chain(t)


def test_backward_compat_no_cam_type_argument():
    """老调用方不传 cam_type（multimodal_vision_processor 就是这样）→ 不炸、照常增强。"""
    t = _proc(BASIC_AUG)._build_transform(448, 448, is_train=True)
    assert "RandomRotation" in _chain(t)


def test_eval_path_is_plain_resize():
    t = _proc(REF_AUG)._build_transform(448, 448, is_train=False, cam_type="face_view")
    assert _chain(t) == ["Resize"]


# ══════════════════════════════════════════════════════════════════════
# 新增：模糊 / 噪声
# ══════════════════════════════════════════════════════════════════════

def test_gaussian_blur_enabled_only_when_prob_gt_0():
    off = _proc({**BASIC_AUG, "gaussian_blur_prob": 0.0})._build_transform(
        448, 448, True, cam_type="face_view"
    )
    assert "RandomApply" not in _chain(off)

    on = _proc({**BASIC_AUG, "gaussian_blur_prob": 0.4})._build_transform(
        448, 448, True, cam_type="face_view"
    )
    assert "RandomApply" in _chain(on)
    wrapped = [
        type(t.transforms[0]).__name__
        for t in getattr(on, "_transforms", on).transforms
        if type(t).__name__ == "RandomApply"
    ]
    assert "GaussianBlur" in wrapped


def test_gaussian_noise_enabled_only_when_prob_gt_0():
    off = _proc({**BASIC_AUG, "gaussian_noise_prob": 0.0})._build_transform(
        448, 448, True, cam_type="face_view"
    )
    assert not any(
        isinstance(getattr(t, "transforms", [None])[0], GaussianNoisePIL)
        for t in getattr(off, "_transforms", off).transforms
        if type(t).__name__ == "RandomApply"
    )

    on = _proc({**BASIC_AUG, "gaussian_noise_prob": 0.2})._build_transform(
        448, 448, True, cam_type="face_view"
    )
    assert any(
        isinstance(t.transforms[0], GaussianNoisePIL)
        for t in getattr(on, "_transforms", on).transforms
        if type(t).__name__ == "RandomApply"
    )


def test_noise_is_last_in_imaging_chain():
    """成像链顺序：光度 → 模糊 → 噪声。"""
    t = _proc(REF_AUG)._build_transform(448, 448, True, cam_type="face_view")
    names = []
    for op in getattr(t, "_transforms", t).transforms:
        if type(op).__name__ == "RandomApply":
            names.append(type(op.transforms[0]).__name__)
        else:
            names.append(type(op).__name__)
    assert names.index("GaussianBlur") < names.index("GaussianNoisePIL")


# ══════════════════════════════════════════════════════════════════════
# GaussianNoisePIL 本身
# ══════════════════════════════════════════════════════════════════════

def test_gaussian_noise_pil_changes_image_and_keeps_dtype_shape():
    img = Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8))
    torch.manual_seed(0)
    out = GaussianNoisePIL([0.05, 0.05])(img)
    arr = np.asarray(out)
    assert arr.dtype == np.uint8
    assert arr.shape == (16, 16, 3)
    assert not np.array_equal(arr, np.asarray(img))  # 真加了噪声


def test_gaussian_noise_pil_zero_sigma_is_identity():
    img = Image.fromarray(np.full((8, 8, 3), 100, dtype=np.uint8))
    out = GaussianNoisePIL(0.0)(img)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(img))


def test_gaussian_noise_pil_clamps_to_uint8_range():
    """极端 sigma 也不能溢出/回绕（结果钳到 [0, 255]）。"""
    img = Image.fromarray(np.full((8, 8, 3), 250, dtype=np.uint8))
    torch.manual_seed(0)
    arr = np.asarray(GaussianNoisePIL(5.0)(img))
    assert arr.min() >= 0 and arr.max() <= 255


def test_gaussian_noise_pil_follows_torch_rng():
    """走 torch 全局 RNG → 同 seed 必同结果（否则 _SeededCompose 的冻结机制对它无效）。"""
    img = Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8))
    n = GaussianNoisePIL([0.01, 0.05])
    torch.manual_seed(42)
    a = np.asarray(n(img))
    torch.manual_seed(42)
    b = np.asarray(n(img))
    np.testing.assert_array_equal(a, b)


# ══════════════════════════════════════════════════════════════════════
# 腕部旋转豁免
# ══════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize(
    "cam_type,expect_rotation",
    [
        ("face_view", True),
        ("left_wrist_view", False),
        ("right_wrist_view", False),
        ("top_view", True),
    ],
)
def test_rotate_wrist_exempt(cam_type, expect_rotation):
    """腕部相机刚性绑定末端，旋转会破坏「图像-末端位姿」对应 → 显式开启后应跳过旋转。"""
    t = _proc({**BASIC_AUG, "rotate_wrist_exempt": True})._build_transform(
        448, 448, True, cam_type=cam_type
    )
    assert ("RandomRotation" in _chain(t)) is expect_rotation


def test_rotate_wrist_exempt_does_not_drop_other_transforms():
    """豁免只去掉旋转，裁剪/颜色不受影响。"""
    t = _proc({**BASIC_AUG, "rotate_wrist_exempt": True})._build_transform(
        448, 448, True, cam_type="left_wrist_view"
    )
    assert _chain(t) == ["RandomResizedCrop", "ColorJitter"]


# ══════════════════════════════════════════════════════════════════════
# 光度组概率
# ══════════════════════════════════════════════════════════════════════

def test_photometric_prob_1_is_bare_jitter_not_randomapply():
    """显式 prob=1.0 → 走分组，但不套 RandomApply(p=1 恒真，白耗一次 RNG)。"""
    t = _proc({**BASIC_AUG, "photometric_jitter_prob": 1.0})._build_transform(
        448, 448, True, cam_type="face_view"
    )
    assert _chain(t) == ["RandomRotation", "RandomResizedCrop", "ColorJitter", "ColorJitter"]


def test_photometric_prob_lt_1_wraps_in_randomapply():
    """prob<1 → 整组套 RandomApply，产出 (1-p) 比例的干净图。"""
    t = _proc({**BASIC_AUG, "photometric_jitter_prob": 0.9})._build_transform(
        448, 448, True, cam_type="face_view"
    )
    chain = _chain(t)
    assert chain.count("RandomApply") == 1
    outer = [
        op
        for op in getattr(t, "_transforms", t).transforms
        if type(op).__name__ == "RandomApply"
    ][0]
    assert outer.p == 0.9


def test_luminance_and_chroma_groups_are_independent():
    t = _proc(
        {**BASIC_AUG, "luminance_jitter_prob": 0.5, "chroma_jitter_prob": 0.7}
    )._build_transform(448, 448, True, cam_type="face_view")
    probs = sorted(
        op.p
        for op in getattr(t, "_transforms", t).transforms
        if type(op).__name__ == "RandomApply"
    )
    assert probs == [0.5, 0.7]


def test_zero_jitter_strength_drops_the_group():
    """色度强度全 0 + 显式开分组 → 色度组整个消失，只剩光度组。"""
    t = _proc(
        {
            **BASIC_AUG,
            "photometric_jitter_prob": 1.0,   # opt-in 分组语义
            "color_jitter_saturation": 0,
            "color_jitter_hue": 0,
        }
    )._build_transform(448, 448, True, cam_type="face_view")
    assert _chain(t).count("ColorJitter") == 1


# ══════════════════════════════════════════════════════════════════════
# 相机级开关
# ══════════════════════════════════════════════════════════════════════

def test_camera_gate_routes_individual_operations_with_fixed_order():
    aug = {
        **BASIC_AUG,
        "camera_gate": {
            "random_rotation": ["face_view"],
            "random_crop_resize": ["face_view"],
            "random_translate": ["face_view"],
            "random_directional_motion_blur": ["left_wrist_view"],
            "color_jitter": ["face_view", "left_wrist_view"],
        },
        "random_translate": {"max_dx": 15, "max_dy": 15},
        "directional_motion_blur": {
            "probability": 0.5,
            "angle_radians": [0.0, 3.14],
            "length": [1.0, 8.0],
            "kernel_size": 11,
        },
    }
    processor = _proc(aug)
    face = processor._build_transform(448, 448, True, cam_type="face_view")
    wrist = processor._build_transform(448, 448, True, cam_type="left_wrist_view")
    assert _chain(face) == [
        "RandomRotation",
        "RandomResizedCrop",
        "RandomEdgeTranslatePIL",
        "ColorJitter",
    ]
    assert _chain(wrist) == [
        "Resize",
        "RandomDirectionalMotionBlurPIL",
        "ColorJitter",
    ]


def test_missing_operation_gate_applies_to_every_camera():
    aug = {
        **BASIC_AUG,
        "camera_gate": {"random_rotation": ["face_view"]},
        "random_translate": {"max_dx": 5, "max_dy": 5},
    }
    wrist = _proc(aug)._build_transform(
        448, 448, True, cam_type="left_wrist_view"
    )
    assert _chain(wrist) == [
        "RandomResizedCrop",
        "RandomEdgeTranslatePIL",
        "ColorJitter",
    ]


def test_camera_gate_rejects_unknown_operation():
    aug = {**BASIC_AUG, "camera_gate": {"typo_translate": ["face_view"]}}
    with pytest.raises(ValueError, match="unknown operations"):
        _proc(aug)._build_transform(448, 448, True, cam_type="face_view")


def test_camera_gate_rejects_non_list_camera_names():
    aug = {**BASIC_AUG, "camera_gate": {"random_rotation": None}}
    with pytest.raises(ValueError, match="must be a list of camera names"):
        _proc(aug)._build_transform(448, 448, True, cam_type="face_view")


def test_transform_order_is_rejected():
    aug = {**BASIC_AUG, "transform_order": {"face_view": ["color_jitter"]}}
    with pytest.raises(ValueError, match="transform_order is not supported"):
        _proc(aug)._build_transform(448, 448, True, cam_type="face_view")

def test_cam_augmentation_list_empty_augments_all():
    t = _proc(BASIC_AUG, cam_list=[])._build_transform(
        448, 448, True, cam_type="face_view"
    )
    assert "RandomResizedCrop" in _chain(t)


def test_cam_augmentation_list_gates_cameras():
    p = _proc(BASIC_AUG, cam_list=["face_view"])
    inside = p._build_transform(448, 448, True, cam_type="face_view")
    outside = p._build_transform(448, 448, True, cam_type="left_wrist_view")
    assert "RandomResizedCrop" in _chain(inside)
    assert _chain(outside) == ["Resize"]  # 列表外 → 确定性 resize


def test_window_frames_share_one_camera_transform_draw():
    processor = VideoVisionProcessor(
        cam_augmentation_args=BASIC_AUG,
    )
    frame = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    processor._aug_seed = 123
    try:
        output = processor.process(
            {"cam0": [frame, frame.copy(), frame.copy()]},
            {"cam0": "face_view"},
            num_history=1,
            num_future=1,
            is_train=True,
        )
    finally:
        processor._aug_seed = None

    transformed = [np.asarray(image) for image in output["image_sequence"][0]]
    np.testing.assert_array_equal(transformed[0], transformed[1])
    np.testing.assert_array_equal(transformed[0], transformed[2])


# ══════════════════════════════════════════════════════════════════════
# 跨相机一致性的 seed 偏移
# ══════════════════════════════════════════════════════════════════════

def test_cam_seed_offset_is_stable_and_distinct():
    """必须跨进程稳定（不能用 hash()，PYTHONHASHSEED 会让它每次不同）。"""
    from x2robot_dataset_v2.processors.vision.base import VisionProcessorMixin as M

    a = M._cam_seed_offset("face_view")
    b = M._cam_seed_offset("left_wrist_view")
    assert a != b
    assert a == M._cam_seed_offset("face_view")  # 稳定
    assert 0 <= a < 2 ** 32
