# Third-Party Notices

This repository includes or adapts code from the projects listed below. Source
files that already carry upstream copyright and license headers keep those
headers in place.

## Apache-2.0 Components

The full Apache License 2.0 text is provided in `../LICENSE`.

- The following files adapt code or structure from `Physical-Intelligence/openpi`,
  licensed under Apache-2.0:
  - `wall_x/model/pi0/pi0_pytorch.py`
  - `wall_x/model/pi0/preprocessing_pytorch.py`
  - `wall_x/model/pi0/gemma_pytorch.py`
- `wall_x/model/qact/qwen2_5/configuration_qwen2_5_vl.py` and
  `wall_x/model/qact/qwen2_5/modeling_qwen2_5_vl.py` include Qwen /
  Hugging Face derived code, licensed under Apache-2.0.
- `wm-infer/wm_infer/models/vga_35b/` adapts code from DiffSynth-Studio (commit
  208d3aba, Copyright 2023 Zhongjie Duan), licensed under Apache-2.0. The license
  text is in `../third_party/diffsynth-studio/LICENSE`.
- VGA-35B runs on MiniMax-H3 FL2VA files, which users download separately, and
  its published weights are a Model Derivative of MiniMax-H3. Both are licensed
  under the MiniMax H3 Community License Agreement, except the Qwen3-VL-32B text
  encoder in the FL2VA files, which is licensed under Apache 2.0. The agreement
  applies only within its Applicable Territory; see `../wm-infer/docs/vga-35b.md`.

## Historical MIT notice

The following notice covers code adapted from `LIBERO/libero/libero/envs/venv.py`
in earlier versions of this repository. That code is not included in the current
source tree; the notice is retained for attribution.

Copyright (c) 2023 Lifelong Robot Learning

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Generated CUDA Kernel Sources

Generated CUDA kernel source files are not distributed in this repository. Any
generated files must preserve the upstream copyright and
license headers emitted by the generator.

## Bundled runtime components

- DMuon is distributed under Apache-2.0. Its license and attribution notices are
  included in `third_party/dmuon/LICENSE` and `third_party/dmuon/NOTICE`, and in
  the built distribution metadata. `dmuon/_core/internal_utils.py` copies the
  executable statements of four PyTorch FSDP2 v2.7.0 utility functions, with
  local integration docstrings. The corresponding BSD-3-Clause
  core license is retained in `third_party/pytorch/LICENSE`. The SYRK kernel
  also adapts `fused-muon/csrc/syrk_common.cuh`; Xingchen Liu and contributors'
  Apache-2.0 declaration is retained in `third_party/fused-muon/LICENSE`, with
  local Python CuteDSL porting notices in the source. The retained declaration
  corresponds to public revision `740a4d76253e7277da4fd7cf911bed7bd482b31f`.
  The separate `gram-newton-schulz` upstream `pyproject.toml` declares MIT
  (`license = {text = "MIT"}`); no standalone LICENSE file was found. Users
  should confirm the upstream terms before redistribution; this does not
  substitute a different Muon project's MIT license.
- `wall_x/model/vga/modeling/wan_camera_controller.py` copies `Camera` from
  [CameraCtrl `cameractrl/data/dataset.py`](https://github.com/hehao13/CameraCtrl/blob/af45a7a0dbeedb7f6ed66aac4a9e5411a279f0d2/cameractrl/data/dataset.py),
  and `get_relative_pose` and `ray_condition` from its
  [`inference.py`](https://github.com/hehao13/CameraCtrl/blob/af45a7a0dbeedb7f6ed66aac4a9e5411a279f0d2/inference.py),
  under Apache-2.0. The implementation follows that public revision. Local
  integration docstrings were added;
  `ray_condition` uses `torch.linalg.cross` instead of `torch.cross` for API
  compatibility. The complete upstream license is retained in
  `../third_party/cameractrl/LICENSE`, obtained from the
  [upstream `LICENSE.txt`](https://github.com/hehao13/CameraCtrl/blob/main/LICENSE.txt).
- The bundled dataset runtime, Harrix inference runtime and shared robot
  utilities are company-owned components included under this repository's
  Apache-2.0 license. Their integrated features and per-file checksums are
  recorded in `third_party/versions.json`. Files derived from an upstream
  project retain their existing copyright and license headers.

The public export excludes production data, internal configuration files and data
manifests. Users must supply authorized external resources and confirm
redistribution rights. Synthetic test fixtures may be included; they contain no
production data.

## Source provenance

- VAP: model runtime, recipes and core tests.
- uni: runtime at `wall_x.model.uni.runtime`.
- VGA: model runtime and distributed-training optimization.

Per-file provenance is recorded in `docs/source-provenance.json`.
