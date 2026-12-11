# 公开依赖与可移植训练

## 基础环境

`requirements.txt` 是三模型基础训练、数据处理、监控和测试的 Python 3.11/Linux 参考环境。直接依赖和传递依赖都固定为精确版本，不包括本地 wheel、私有 SDK 目录或凭据。此文件记录公开可复现配方；已有本地环境不能替代按此配方建立的环境。

公开安装以 `requirements.txt`、其配套公开分发文件及 SHA256 清单为准，不能在验证或部署时临时升级解析器。推荐使用单独的构建环境和运行环境：从公开 PyPI/PyTorch 官方索引选择精确文件并记录 SHA256；下载时可使用提供同一文件字节的公开镜像，但最终仍须匹配该公开 SHA256。DeepSpeed 和项目 wheel 在独立构建环境中生成，运行环境只安装 wheel。构建工具、安装器和三模型运行锁分开核验，不能用当前机器已有环境、私有 wheel 目录或源码 `PYTHONPATH` 代替。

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

这里的 `./public-*` 是部署者准备的公开输入目录示例，不含私有包；`requirements-build.txt` 中同时属于运行依赖的 `packaging` 必须保留。运行环境在 `pip check` 后移除不属于运行锁的 wheel，并按 `requirements.txt` 的全部 121 项及显式 `pip==24.0` 检查精确版本。安装项目 wheel 后先运行安装包 tiny，再运行源码资产测试；`tools` 的训练准备、runtime check 和 checkpoint 转换工具随 wheel 安装。资产测试可以读取源码配置和 fixture，但不得把源码包或工具目录加入 `PYTHONPATH`。

torch 与 torchvision 使用同一组 PyTorch 官方 CUDA wheel，清单中的 `+cu130` 标记是公开 wheel 的构建版本，不是硬件型号。底层驱动和 CUDA 运行库需与这些公开 wheel 兼容。该清单固定 Linux/Python 3.11 的公开解析结果；其他平台或 Python 版本需另行解析，不能直接沿用此闭包。基础锁使用公开 torch 2.12.1+cu130；更早的 2.10.0+cu130 在多流 CUDA 测试中出现 cuBLAS 初始化失败，不作为推荐训练环境。只做 CPU 配置检查时，可另行生成 CPU wheel 清单；本文件的 CUDA 包版本不能替换成不带对应 wheel 来源的同名通用包。CPU smoke 不证明正式分布式 BF16 训练的数值或稳定性能。

VGA 正式数据模板启用 `check_metadata_frame_alignment=true`，默认通过公开 FFmpeg 项目的 `ffprobe` 可执行程序读取视频元数据。需从操作系统公开软件源或 [FFmpeg 官方下载页](https://ffmpeg.org/download.html)安装 FFmpeg，并保证 `ffprobe` 在 `PATH` 中；也可用 `FFPROBE` 显式指定可执行文件。`imageio-ffmpeg` 是 Python 包，不提供这个 `ffprobe` 命令，不能替代该项检查。VGA 启动前的 runtime check 会按实际数据模板验证这一要求。

`WALLX_MODEL_ROOT` 默认是仓库内的 `models/`，`RUN_ROOT` 默认是 `runs/`。公开模型 ID 例如 `Wan-AI/Wan2.2-TI2V-5B` 会映射到模型根目录；训练不自动联网下载模型。按目标模型指南准备公开官方权重和 tokenizer；VGA 正式配方还需要 Wan2.1-T2V-1.3B 的 T5 与 google tokenizer（加载器默认把 T5 重定向到该模型），与 Wan2.2-TI2V-5B 的 DiT/VAE38 放在同一 WALLX_MODEL_ROOT 下。`${DATA_ROOT}` 是外部数据挂载的显式部署输入，不包含仓库默认私有地址。VGA 资源包由 `${DATALIST_ROOT}` 显式指定；代码不会回退到私有目录或随仓生产 manifest。

wheel 分发 Python 包及其包内资源，但不自带完整训练 recipe 和启动脚本。上述安装、配置与训练命令从源码 checkout 执行；完整训练还需要源码仓中的 `configs/`、`scripts/`，以及通过环境变量显式提供的外部模型、数据和资源。单独安装 wheel 不等于获得可直接运行的完整训练工作区。

## 三模型主路径

| 模型 | 正式 recipe 所需主要组件 | 公开可选 kernel |
| --- | --- | --- |
| VAP | PyTorch FlexAttention、FSDP2、随仓 DMuon、公开 transformer/数据组件 | DMuon 的可选 SYRK/fast-clip 扩展，未默认启用 |
| uni | PyTorch SDPA、FSDP2、AdamW、公开 transformer/数据组件 | 不要求 FlashAttention |
| VGA | PyTorch SDPA、FSDP2、AdamW、AV 解码、随仓 streaming runtime | Flash/Sage/CuTe 分支按实现条件启用，不随基础环境静默切换 |

`deepspeed` 只用于可选首步 FLOPs profiler，正式 recipe 的 optimizer 不依赖它。锁定的 `deepspeed==0.18.9` 在公开 PyPI 只有源码分发（sdist），没有 wheel；其传统 setuptools 构建在 CUDA Torch 环境下会追加 `nvidia-ml-py` 运行依赖，因此该公开包以精确版本包含在基础锁中。`requirements-build.txt` 单独固定 DeepSpeed 传统构建和本项目 wheel 所需的公开构建工具（setuptools==84.2.1、wheel==0.48.0、packaging==24.2）；其中 wheel 不加入三模型运行锁。运行锁自身要求 setuptools==81.0.0 与 packaging==24.2，setuptools 由 torch 的运行依赖引入；构建工具与运行锁版本分开，不能互相替代。离线安装须先按 `requirements-build.txt` 准备独立构建输入，并准备固定版本的公开 pip 安装器；当前验证使用 `pip==24.0`，它只是安装工具，不计入 121 项训练运行依赖。运行环境的第三方 wheel 只使用经公开 SHA256 核验的公开分发；DeepSpeed 与项目 wheel 在独立构建环境生成、记录构建后 SHA256，不把构建工具带入运行环境，也不能使用未验证的本地构建缓存代替。构建工具和安装器版本必须在验证报告中显式列出；不需要留在运行环境的构建工具应移除，作为运行依赖的 `packaging` 不能误删，安装器也不能因不在运行锁中而被静默忽略。`rich` 缺失时 uni 有普通日志回退，但基础清单仍包含它以统一运行环境。`sentencepiece` 覆盖随仓数据组件的可选 tokenizer 路径。`av` 是 VGA 默认解码 backend，不能用未安装的 decoder 包替代。

wheel 的 `dependencies` 声明默认三模型训练及随仓数据组件的直接运行依赖，包括 VGA 数据处理所需的 `opencv-python-headless`、已启用 Triton residual norm 所需的 `triton`、随仓数值组件所需的 `numba`，以及公共 Adapter/模型代码直接导入的 `tqdm` 和 `packaging`。`numpydantic` 仅由 `tyro` 传递引入，不重复声明为直接依赖。可选能力使用独立 extras：`profiling`（DeepSpeed、rich）、`evaluation`（accelerate）和 `dataset-tokenizer`（sentencepiece）。完整 `requirements.txt` 仍包含这些用于基础测试、监控和可选组件的公开固定版本，但不因此把所有传递依赖声明成 wheel 直接依赖。

## 公开发行范围与验证边界

以下可选集成、历史分支和外部资源适配代码随源码保留供参考，但**不在公开验证范围内**：不保证可安装、可运行、数值等价或性能已验证；使用前需自行提供外部依赖并完成验证。默认 VAP、uni、VGA 训练与 `wm-infer` 主路径不依赖这些分支。

公开源码和 wheel 不包含生产数据、内部配置或数据清单；这些资源由部署侧授权提供。`docs/release_excludes.json` 约束公开发行中排除的 JAX/MXFP8 等非默认分支。`wall_x/jax_openpi/`、其 JAX 专用策略/engine 入口，以及 VAP MXFP8 kernel 实现不属于公开发行范围。默认 VAP BF16、uni 和 VGA 不依赖这些分支；显式选择未随发行版提供的 MXFP8/JAX 分支时会提前失败，不会回退到另一套算法。

VGA `model.action_as_condition` 的未公开 tokenizer 限制见下文；该可选分支不在公开验证范围内。VGA event streaming 数据路径需要 TorchCodec 和兼容 JuiceFS `Client.warmup` 的接口，是非默认可选项，不属于公开发行内容；默认 direct/AV 训练不依赖它或其额外软件。

以下历史/可选代码不作为公开可运行承诺。旧版 `x2robot_v1` 数据后端仍要求未随仓提供的 `x2robot_dataset`；VGA USP 要求未声明的 `xfuser` 和未随仓提供的 `wall_x.model.distributed.xdit_context_parallel`；独立权重转换诊断仍引用未随仓提供的 `wall_x.infer.qwen2_5_based`。这些路径均不属于三条默认 recipe，不在公开验证范围内，不能用 SDPA/direct 默认路径的结果替代它们的验证。

Harrix 的 Qwen3.5 评测使用 Wall-X 模型（`engine: vanilla`）。RoboTwin、RoboDojo、LIBERO 评测和 Qwen2.5 overlay 可能需要额外的仿真依赖或 FlashAttention 2。`spatial_tokenizer`、DiffSynth、Sora、`causal_conv1d`、FLA、FlashMask、TorchCodec 和 Decord 属于可选配置路径。默认 VGA 使用已锁定的 AV 解码。Qwen2.5/Qwen3 VLA 的 `joint.py` 静态导入 FlashAttention 2 API，这些 VLA 路径需要相应版本。

## 可选 LeRobot 数据后端

`dataset_type=lerobot` 的 loader 需要公开 `lerobot` 包；它不是上述三条默认 recipe 的数据后端。`requirements-lerobot.txt` 是 Python 3.11/Linux 下的**独立完整环境**，使用 LeRobot 官方 `wallx` extra 对应的 `transformers==4.49.0`，以及与其兼容的 Hugging Face、tokenizer、AV 和视频解码依赖。该环境的 158 包公开 wheel 闭包已在独立 Python 3.11 venv 完成隔离安装与精确版本校验（158/158，requirements sha256 f84992969de372bda467e533251fc5e3b75ce8f89dc7328ea2d62de01d76a328，installer pip==26.3，无 host site-packages），并在真实 LeRobot 0.4.4 本地数据集 fixture 上通过 DataLoader/可选 VGA bridge smoke（2 episodes/6 samples）；该结论只覆盖 LeRobot 数据后端 smoke，不包含生产 streaming、训练、数值或性能。不要把它安装到默认 `requirements.txt` 环境，也不要用该兼容环境替换三模型数值验收环境。其公开依赖解析不等于数据后端数值或生产性能已验证。

```bash
python3.11 -m venv .venv-lerobot
.venv-lerobot/bin/python -m pip install -r requirements-lerobot.txt
.venv-lerobot/bin/python -m pip install --no-deps .
```

## 可选 kernel 清单

`requirements-kernels.txt` 只声明公开可获取的精确版本，不表示它们在当前机器、当前模型配置下已经通过编译、数值或性能验收。基础训练不需要安装它；安装也不自动启用模型开关。

公开 prerelease `flash-attn-4==4.0.0b38` 必须显式写出版本，普通 prerelease 不可见的安装查询不能作为“不存在公开包”的依据。DMuon SYRK 使用 `requirements-kernels.txt` 中的公开 CuTe/TVM/DLPack 包；缺失时保持原有无 kernel 回退，不把 SKIP 当成数值通过。

## VGA 数据 backend

默认 `scripts/vga/train_prepared_mot.sh` 选择 `configs/models/vga/data_direct.yaml`。它从 `${DATA_ROOT}` 原地读取数据，不需要 JuiceFS 或其他存储 SDK，不删除源数据，也不改变 episode 清单或样本顺序声明。`DATA_TEMPLATE=configs/models/vga/data.yaml` 保留 JuiceFS cache-group backend，两者的数据 I/O 和稳定性能必须分别实测。

JuiceFS backend 需要带 `Client(volume, ...)` 和 `warmup(path, threads/check/evict)` 的兼容客户端。公开 PyPI `juicefs==0.0.4` 没有这些接口，故未列入基础或可选公开安装清单。不要设置 `JFS_SDK_PATH` 注入私有目录；公开 direct 路径不需要它。JuiceFS 部署的客户端兼容性和性能是另行验证事项。

VGA `model.action_as_condition` 是关闭的可选分支，正式 recipe 不使用它。它引用的外部 `x2robot_tokenizer` 未在公开 PyPI 找到，当前不能声称该分支可由公开包复现。不要在基础环境中静默替换成不同 tokenizer。

## 测试与验证范围

`pytest` 与 `pytest-timeout` 已包含在基础清单。安装后至少运行：

```bash
"$PYTHON" -m pytest tests/test_vga_public_runtime.py -q
"$PYTHON" -m pytest tests/vap/test_infra_config_roundtrip.py -q
"$PYTHON" -m wall_x.config.cli config validate configs/models/uni/optimized_infra.yaml
```

通过导入、配置解析或 tiny smoke 不等于三模型生产语义和稳定性能不变。生产验收需要固定初始 checkpoint、batch/RNG、完整梯度/权重比较、规定执行顺序和独立稳态测量。
