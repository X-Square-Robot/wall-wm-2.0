"""Camera / view related constants shared by wall-x and x2robot_dataset.

Two distinct mappings live here because the same logical view feeds two
different downstream consumers:

- ``CAM_NAME_MAPPING`` (internal name → human-readable display) is used
  in prompt strings: "front view", "left wrist view".
- ``cam_mapping`` (internal name → mp4 file basename) is used by
  wall-x trainers to locate the right video file on disk.

Both directions need to stay synchronized between the two repos, so they
live together.

``PHYSICAL_VIEW_IDS`` is the wall-x RoPE positional encoding for views;
shared because future processors / data adapters may need to honor the
same ordering.

``VIEW_SLOT_KEYS`` / ``get_view_slot_keys`` are vg_processor's slot
naming convention (``view1`` / ``view2`` / …).
"""

# Internal view name → human-readable prompt label.
CAM_NAME_MAPPING = {
    "face_view": "front view",
    "left_wrist_view": "left wrist view",
    "right_wrist_view": "right wrist view",
    "move1_view": "move view",
    "move2_view": "move view",
    "wall_view": "wall view",
    "top_view": "top view",
    "side_view": "side view",
    "global_view": "global view",
    "camera_left_wrist": "left wrist view",
    "camera_right_wrist": "right wrist view",
    "left_side_view": "left side view",
    "third_view": "third view",
    "right_side_view": "right side view",
}


# Internal view name → mp4 file basename inside a trajectory directory.
cam_mapping = {
    "face_view": "faceImg",
    "left_wrist_view": "leftImg",
    "right_wrist_view": "rightImg",
    "move1_view": "move1Img",
    "move2_view": "move2Img",
}


# Physical camera ID for RoPE view position encoding.
# face=1, left=0, right=2 corresponds to the typical rgb_keys order; other
# views are assigned 3, 4, … in declaration order.
PHYSICAL_VIEW_IDS = {
    "face_view": 1,
    "left_wrist_view": 0,
    "right_wrist_view": 2,
    "move1_view": 3,
    "move2_view": 4,
    "wall_view": 5,
    "top_view": 6,
    "third_view": 7,
    "side_view": 8,
    "left_side_view": 9,
    "right_side_view": 10,
    "camera_left_wrist": 11,
    "camera_right_wrist": 12,
    "global_view": 1,  # global_view 与多模态数据都视为 face_view
    "multi_modal": 1,
}


# vg_processor 输出的统一视角 slot 键名（obs / next_obs 中的 key）。
VIEW_SLOT_KEYS = ["view1", "view2", "view3"]


def get_view_slot_keys(n: int) -> list:
    """Generate slot key names based on actual view count, e.g. ['view1'] / ['view1','view2']."""
    return [f"view{i + 1}" for i in range(n)]


__all__ = [
    "CAM_NAME_MAPPING",
    "cam_mapping",
    "PHYSICAL_VIEW_IDS",
    "VIEW_SLOT_KEYS",
    "get_view_slot_keys",
]
