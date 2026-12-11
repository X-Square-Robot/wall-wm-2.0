# 数据与监督

## 公开资源边界

训练代码不包含原始视频、模型权重或生产 episode 清单。VGA 的 recipe manifest、来源清单、AV-sync、质量过滤、动作归一化统计及 inventory 从 `${DATALIST_ROOT}` 指定的外部资源包加载。该变量必须显式设置，目录由使用者提供并确认数据许可与隐私条件。

```bash
export DATA_ROOT=/path/to/shared-data
export DATALIST_ROOT=/path/to/public-training-resources
export RUN_ROOT=runs
source scripts/env.sh
```

资源包使用 `pretrained/resources/<bundle>/manifest.json` 记录必需文件、来源分片和 inventory 的 SHA256。`tools/prepare_training.py` 只解析路径和校验资源，不生成替代统计、不扫描或改写原始数据。缺失资源或哈希不匹配会失败，不会回退到私有路径。

生产数据、内部配置和数据清单不随公开源码发布。公开资源包需要由使用者提供并确认授权；本仓不提供 VGA 生产数据的一键公开复现。uni 的 tiny 示例可用于不依赖这些资源的训练链路 smoke。

## 外部统计、量程与映射

公开源码不随附部署侧的硬件量程、动作统计、robot-id 映射或灵巧手关节表。需要这些数据的部署通过以下显式配置提供，未配置时相关路径会明确失败，不会静默使用另一套数值：

| 配置 | 内容 | 未配置时 |
| --- | --- | --- |
| `X2ROBOT_ACTION_STATS_PATH` | 按 dataset/DOF 的 min/delta 等统计 JSON | 默认统计为空；需要统计的 normalizer 直接报错，除非配方显式提供 `customized_action_statistic_dof` |
| `X2ROBOT_HAND_REMAPS_PATH` | 灵巧手原始关节到 22 维 canonical 布局的映射 JSON | 灵巧手动作键明确报错 |
| `X2ROBOT_TYPE_MAP_PATH` | robot-id → robot-type 映射 JSON | robot-id 提示词回退到数据集级名称 |
| `ROBOT_TYPE_MAP_FILE` | 数据集 identity 使用的 robot-id 映射 | 不应用 map，按原有回退处理 |
| `X2ROBOT_DOMAIN_REGISTRY_PATH` | 数据集/机器人域注册表 JSON，可提供 `robot_name_mapping`、`freq_mapping`、`robot_type_mapping`、`text_processor_robot_name_mapping`、`text_processor_freq_mapping`、`vga_camera_backends`、`serving_robot_type_aliases`、`action_dataset_names`、`x2_dataset_names`、`rd_dataset_names`、`ex_dataset_names`、`raw_to_canonical_dataset_type`、`robot_type_lookup_datasets`、`text_template_robot_type_lookup_datasets`、`default_dataset_type`、`rl_default_dataset_type`、`rl_offline_task_id`、`vr_command_controller` 和 `pretrain_multimodal_cache_path_markers` | 只用公开数据集与通用机器人条目；内部数据集和 robot type 不会被识别 |

VGA 的 `gripper_ratio_by_domain` 具体量程不在公开模板中；部署侧通过 `DATA_TEMPLATE` 指向自己的数据模板提供。动作统计的 `_provenance.gripper_ratio_by_domain` 与数据配置不一致（包括统计带映射而配置未设置）时，训练在首次读取统计时报错。公开模板也不内置任何 dataset type 名称：`master_follower.episode_types` 与 `proprio_drop_domains` 由 `MASTER_FOLLOWER_EPISODE_TYPES`、`PROPRIO_DROP_DOMAINS`（JSON 列表）在训练准备时填入，`streaming.episode_type` 未写出时取注册表的 `default_dataset_type`；注册表的 `vr_command_controller` 给出遥操作控制器名称，未配置时不会把任何 episode 识别为带 VR 指令流。公开模板不包含任何型号专属域或行程/标定数值。动作统计和映射文件必须与所用 checkpoint 的训练配置一致，混用会改变归一化或关节散射。

`X2ROBOT_DOMAIN_REGISTRY_PATH` 必须在进程启动前设置；它指向的 JSON 必须是对象，只接受上述键。未知键、类型错误、文件缺失或 JSON 损坏都会立即报错，不会静默忽略配置错误。未设置该变量时，内部数据集名、robot type 与频率不出现在公开常量中，依赖它们的 episode 会按“未知数据集类型”处理，而不是回退到某个内部默认值。

## 读取过程

1. rank0 streaming scheduler 发现并调度 episode，签发 descriptor 和 lease。
2. reader 根据 caption/window、AV-sync 和过滤结果定位视频帧及动作序列。
3. worker 解码图像，构造窗口、图像有效性、动作 mask、chunk-relative target 和 proprio。
4. batch collate/epilogue 生成模型输入；被拒绝样本仍归还 lease credit。
5. trainer 在进入 FSDP 模型运算前检查全坏批标记，保持各 rank 的训练步数一致。

过滤包括 QC/reject、静态窗口、takeover 注释与 lag margin、可用视角、窗口运动、动作跳变和缺失标签。被要求使用 master target 的域不能用 follower 数据静默替代。

## Action 与归一化

Action horizon128、chunk32。位置使用世界坐标中的 chunk-relative 位移，linear200 统计；rotation6D 使用 identity-centered scalar normalization。`translation_step_scale` 和 `translation_companding` 都是 `none`。

AV-sync 与 master/follower lag 分开处理。后者从原始双臂序列估计对齐，在配置的范围内修正 target 索引；padding、缺失 DOF 与 video-only 样本由显式 mask 表示。动作与 proprio 统计在 checkpoint 保存时解析并内嵌，部署不依赖训练机器上的统计路径。

## 资源与内存

原始视频、模型权重、解码缓存和训练输出不纳入 Git。公开入口默认 direct 读取；可选 JuiceFS backend 的缓存组与凭据从环境读取，且需要兼容客户端。

Action 和 master-stream 缓存按字节及条目数设置上限；worker 使用已有 GC/空闲页回收逻辑，启动脚本设置 `MALLOC_ARENA_MAX=2`。全坏批先执行有界的本地重取；超过16次重试后输出同步跳过标记，所有 rank 一起放弃当前批次，不推进 optimizer/global step。


## uni `uni_npz` manifest 与 NPZ 字段

`data.dataset_type: uni_npz` 读取 UTF-8 JSONL manifest，每行至少包含：

- `npz`：NPZ 路径；相对路径按 manifest 所在目录解析；
- `instruction`：非空文本；或同时配置 `data.instruction_table` 与 `data.instruction_sha256`，并在行内提供 `task`。

每个 NPZ 使用 `allow_pickle=False` 读取。默认 `image_size=[384,320]`、`action_horizon=32`，动作维度为 `model.action_dim`（当前配方 26）：

- `frames`：`uint8 [9,H,W,3]`，H/W 与 `image_size` 一致；也可提供单帧 `image`：`uint8 [H,W,3]`，加载器会复制为 9 帧，但需要完整视频的任务仍要求 `frames`；
- `action`：`float32 [32,D]`；
- `action_dof_mask`：可选 `bool [32,D]`；
- `action_valid`：可选 `bool [32]`；
- `frame_valid`：可选 `bool [9]`，首帧必须有效。

`model.num_history_frames=5` 时 NPZ 还必须包含：

- `history_frames`：`uint8 [5,H,W,3]`；
- `history_valid`：`bool [5]`；
- `history_temporal_ids`：`[5]`；
- `history_episode_positions`：`[5]` 整数；
- `history_current_episode_position`：标量整数。

`history_sampling=sparse` 要求 `history_valid` 左填充，episode position 恰为 current-160/current-128/current-96/current-64/current-32，RoPE id 为 `[0,8,16,24,32]`，无效帧像素为零。H0（`num_history_frames=0`）不得包含上述 history 字段。字段缺失、形状、dtype、未来帧或历史对齐不符合上述规则时会在加载阶段失败。
