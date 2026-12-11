# VAP 启动方式

请使用仓库根目录的统一入口，并准备生产模板所需的环境变量：

```bash
bash scripts/train.sh configs/models/vap/optimized_infra.yaml
```

VAP 的模型专有优化通过 recipe 的 `model.optimizations` 触发，示例见
`configs/models/vap/optimized_infra.yaml`（生产模板）；50-step 合成数据性能测试使用
`configs/models/vap/benchmark_infra_test.yaml`。分布式缓存配置通过部署环境显式提供。
