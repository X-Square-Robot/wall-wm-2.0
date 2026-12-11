"""wall_x.rl — RLT algorithm components.

自包含 RLT（RL Token, PI）算法栈：
- ``models/``   —— RLT 组件 encoder / actor / critic（架在冻结 pi05 之上的小 RL 模块，
                   不是与 pi0/qact 平级的 model 族）。
- ``adapters/`` —— off_policy 契约基类 + RLTTD3Adapter（TD3 actor/critic）+
                   RLTEncDecAdapter（encoder 预热，SL 形态）。
- ``trainer/``  —— encoder warmup / off-policy algorithm trainers +
                   train_rl.py entry；distributed backend 复用 shared strategy。
- ``ckpt_pusher`` / ``checkpoint_utils`` —— actor 权重推 model-service + 冻结权重加载。

依赖方向单向：``rl/`` 引用 ``trainer/`` 的共享底座
（supervised trainer / distribution strategy / checkpoint / utils）
与 SL adapter（pi0_model_adapter / base_adapter）；SL 世界不反向依赖 ``rl/``。
"""
