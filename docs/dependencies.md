# 公开依赖与可移植训练

## 基础环境

`requirements.txt` 是三模型基础训练、数据处理、监控和测试的 Python 3.11/Linux 参考环境。

```bash
python3.11 -m venv .venv-build
python3.11 -m venv .venv-runtime
# 先按 requirements-installer.txt、requirements-build.txt 和公开 SHA256
# 准备固定安装器、构建工具、全部运行分发文件及 DeepSpeed sdist（示例目录 ./public-downloads）。
.venv-build/bin/python -m pip install --isolated --no-index --no-deps \
  --find-links ./public-installer -r requirements-installer.txt
.venv-build/bin/python -m pip install --isolated --no-index --no-deps \
  --find-links ./public-build-wheels -r requirements-build.txt
.venv-runtime/bin/python -m pip install --isolated --no-index --no-deps \
  --find-links ./public-installer -r requirements-installer.txt
# 在 .venv-build 中从已核验的 DeepSpeed sdist 构建 wheel；项目 wheel 在依赖安装后构建。
.venv-build/bin/python -m pip wheel --no-build-isolation --no-deps \
  ./public-downloads/deepspeed-0.18.9.tar.gz -w ./public-wheels
# 公开分发逐项核对公开 SHA256；本地构建 wheel 记录构建后的 SHA256。
.venv-runtime/bin/python -m pip install --isolated --no-index \
  --only-binary=:all: --find-links ./public-wheels -r requirements.txt
.venv-runtime/bin/python -m pip check
.venv-build/bin/python -m pip wheel --no-build-isolation --no-deps . \
  -w ./public-wheels
.venv-runtime/bin/python -m pip install --isolated --no-index --no-deps \
  --find-links ./public-wheels wall-wm-2.0==0.1.0
export PYTHON=.venv-runtime/bin/python
source scripts/env.sh
```

这里的 `./public-*` 是您准备的公开输入目录示例；`requirements-build.txt` 中同时属于运行依赖的 `packaging` 必须保留。运行环境在 `pip check` 后移除不属于运行锁的 wheel，并按 `requirements.txt` 的全部 121 项及显式 `pip==24.0` 检查精确版本。安装项目 wheel 后先运行安装包 tiny，再运行源码资产测试；`tools` 的训练准备、runtime check 和 checkpoint 转换工具随 wheel 安装。资产测试可以读取源码配置和 fixture，但不得把源码包或工具目录加入 `PYTHONPATH`。

torch 与 torchvision 使用同一组 PyTorch 官方 CUDA wheel。底层驱动和 CUDA 运行库需与这些公开 wheel 兼容。该清单固定 Linux/Python 3.11 的公开解析结果；其他平台或 Python 版本需另行解析，不能直接沿用此闭包。

VGA 正式数据模板启用 `check_metadata_frame_alignment=true`，默认通过公开 FFmpeg 项目的 `ffprobe` 可执行程序读取视频元数据。需从操作系统公开软件源或 [FFmpeg 官方下载页](https://ffmpeg.org/download.html)安装 FFmpeg，并保证 `ffprobe` 在 `PATH` 中；也可用 `FFPROBE` 显式指定可执行文件。`imageio-ffmpeg` 是 Python 包，不提供这个 `ffprobe` 命令，不能替代该项检查。VGA 启动前的 runtime check 会按实际数据模板验证这一要求。

`WALLX_MODEL_ROOT` 默认是仓库内的 `models/`，`RUN_ROOT` 默认是 `runs/`。公开模型 ID 例如 `Wan-AI/Wan2.2-TI2V-5B` 会映射到模型根目录；训练不自动联网下载模型。按目标模型指南准备公开官方权重和 tokenizer；VGA 正式配方还需要 Wan2.1-T2V-1.3B 的 T5 与 google tokenizer（加载器默认把 T5 重定向到该模型），与 Wan2.2-TI2V-5B 的 DiT/VAE38 放在同一 WALLX_MODEL_ROOT 下。`${DATA_ROOT}` 是外部数据挂载的显式部署输入，不包含仓库默认私有地址。VGA 资源包由 `${DATALIST_ROOT}` 显式指定；代码不会回退到私有目录或随仓生产 manifest。

wheel 分发 Python 包及其包内资源，但不自带完整训练 recipe 和启动脚本。上述安装、配置与训练命令从源码 checkout 执行；完整训练还需要源码仓中的 `configs/`、`scripts/`，以及通过环境变量显式提供的外部模型、数据和资源。

## 三模型主路径

| 模型 | 正式 recipe 所需主要组件 | 公开可选 kernel |
| --- | --- | --- |
| VAP | PyTorch FlexAttention、FSDP2、随仓 DMuon、公开 transformer/数据组件 | DMuon 的可选 SYRK/fast-clip 扩展，未默认启用 |
| uni | PyTorch SDPA、FSDP2、AdamW、公开 transformer/数据组件 | 不要求 FlashAttention |
| VGA | PyTorch SDPA、FSDP2、AdamW、AV 解码、随仓 streaming runtime | Flash/Sage/CuTe 分支按实现条件启用，不随基础环境静默切换 |

`deepspeed` 只用于可选首步 FLOPs profiler，正式 recipe 的 optimizer 不依赖它。锁定的 `deepspeed==0.18.9` 在公开 PyPI 只有源码分发（sdist），没有 wheel；其传统 setuptools 构建在 CUDA Torch 环境下会追加 `nvidia-ml-py` 运行依赖，因此该公开包以精确版本包含在基础锁中。`requirements-build.txt` 单独固定 DeepSpeed 传统构建和本项目 wheel 所需的公开构建工具（setuptools==84.2.1、wheel==0.48.0、packaging==24.2）；其中 wheel 不加入三模型运行锁。运行锁自身要求 setuptools==81.0.0 与 packaging==24.2，setuptools 由 torch 的运行依赖引入；构建工具与运行锁版本分开，不能互相替代。离线安装须先按 `requirements-build.txt` 准备独立构建输入，并准备固定版本的公开 pip 安装器；当前验证使用 `pip==24.0`，它只是安装工具，不计入 121 项训练运行依赖。运行环境的第三方 wheel 只使用经公开 SHA256 核验的公开分发；DeepSpeed 与项目 wheel 在独立构建环境生成、记录构建后 SHA256，不把构建工具带入运行环境，也不能使用未验证的本地构建缓存代替。构建工具和安装器版本必须在验证报告中显式列出；不需要留在运行环境的构建工具应移除，作为运行依赖的 `packaging` 不能误删，安装器也不能因不在运行锁中而被静默忽略。`rich` 缺失时 uni 有普通日志回退，但基础清单仍包含它以统一运行环境。`sentencepiece` 覆盖随仓数据组件的可选 tokenizer 路径。`av` 是 VGA 默认解码 backend，不能用未安装的 decoder 包替代。

wheel 的 `dependencies` 声明默认三模型训练及随仓数据组件的直接运行依赖，包括 VGA 数据处理所需的 `opencv-python-headless`、已启用 Triton residual norm 所需的 `triton`、随仓数值组件所需的 `numba`，以及公共 Adapter/模型代码直接导入的 `tqdm` 和 `packaging`。`numpydantic` 仅由 `tyro` 传递引入，不重复声明为直接依赖。可选能力使用独立 extras：`profiling`（DeepSpeed、rich）、`evaluation`（accelerate）和 `dataset-tokenizer`（sentencepiece）。完整 `requirements.txt` 仍包含这些用于基础测试、监控和可选组件的公开固定版本，但不因此把所有传递依赖声明成 wheel 直接依赖。

## 可选 LeRobot 数据后端

`dataset_type=lerobot` 的 loader 需要公开 `lerobot` 包；它不是上述三条默认 recipe 的数据后端。`requirements-lerobot.txt` 是 Python 3.11/Linux 下的**独立完整环境**，使用 LeRobot 官方 `wallx` extra 对应的 `transformers==4.49.0`，以及与其兼容的 Hugging Face、tokenizer、AV 和视频解码依赖。

```bash
python3.11 -m venv .venv-lerobot
.venv-lerobot/bin/python -m pip install -r requirements-lerobot.txt
.venv-lerobot/bin/python -m pip install --no-deps .
```

## 可选 kernel 清单

`requirements-kernels.txt` 基础训练不需要安装它；安装也不自动启用模型开关。

公开 prerelease `flash-attn-4==4.0.0b38` 必须显式写出版本，普通 prerelease 不可见的安装查询不能作为“不存在公开包”的依据。DMuon SYRK 使用 `requirements-kernels.txt` 中的公开 CuTe/TVM/DLPack 包；缺失时保持原有无 kernel 回退，不把 SKIP 当成数值通过。

## 测试与验证范围

`pytest` 与 `pytest-timeout` 已包含在基础清单。安装后至少运行：

```bash
"$PYTHON" -m pytest tests/test_vga_public_runtime.py -q
"$PYTHON" -m pytest tests/vap/test_infra_config_roundtrip.py -q
"$PYTHON" -m wall_x.config.cli config validate configs/models/uni/optimized_infra.yaml
```

