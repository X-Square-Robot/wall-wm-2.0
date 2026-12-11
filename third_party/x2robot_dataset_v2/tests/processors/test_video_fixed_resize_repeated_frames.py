import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from x2robot_dataset_v2.processors.vision.video_vision_processor import VideoVisionProcessor


@pytest.mark.parametrize("height,width,target", [(48,64,(24,32)), (24,32,(48,64)), (24,32,(24,32))])
@pytest.mark.parametrize("positions", [[0,0,0,1,2,2,2], [0]*7, list(range(7)), [i%3 for i in range(129)]])
def test_fixed_resize_preserves_every_pixel_and_temporal_slot(height, width, target, positions):
    rng=np.random.default_rng(74)
    unique=[rng.integers(0,256,(height,width,3),dtype=np.uint8)for _ in range(max(positions)+1)]
    frames=[unique[i]for i in positions]
    reference=TF.resize(torch.from_numpy(np.stack(frames)).permute(0,3,1,2),
                        list(target),interpolation=InterpolationMode.BILINEAR).permute(0,2,3,1).numpy()
    proc=VideoVisionProcessor(resize_mode="fixed",fixed_height=target[0],fixed_width=target[1])
    history=len(frames)//2
    future=len(frames)-history-1
    out=proc.process({"faceImg":frames},{"faceImg":"face_view"},num_history=history,num_future=future)
    actual=np.stack([np.asarray(frame)for frame in out["image_sequence"][0]])
    np.testing.assert_array_equal(actual,reference)
    assert len(out["image_observations"][0])==history+1
    assert len(out["image_future"][0])==future
    assert (out["orig_height"],out["orig_width"])==(height,width)
    # Repeated output frames stay independently mutable, as before.
    if positions[0]==positions[1]:
        first=out["image_sequence"][0][0]
        first.putpixel((0,0),(int(reference[0,0,0,0])^255,0,0))
        np.testing.assert_array_equal(np.asarray(out["image_sequence"][0][1]),reference[1])


def test_augmented_repeated_frames_keep_per_frame_transform_calls(monkeypatch):
    proc=VideoVisionProcessor(resize_mode="fixed",fixed_height=4,fixed_width=4,
                              cam_augmentation_args={"color_jitter_brightness":0.2})
    calls=[]
    def transform(image):
        calls.append(image)
        return Image.new("RGB",(4,4),(len(calls),0,0))
    monkeypatch.setattr(proc,"_build_transform",lambda *args,**kwargs:transform)
    frame=np.zeros((8,8,3),np.uint8)
    out=proc.process({"cam":[frame]*3},{"cam":"face_view"},1,1,is_train=True)
    assert len(calls)==3
    assert [image.getpixel((0,0))[0]for image in out["image_sequence"][0]]==[1,2,3]
