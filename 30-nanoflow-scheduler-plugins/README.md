# SGL-30 配套代码：片内异构流水线 NanoFlow、调度预算与插件化扩展

纯 Python 3.10+ 标准库模拟器，无需 GPU 或额外依赖，直接验证 SGL-30 正文全部账本与算法：

- `sim_nanoflow_scheduler.py`：
  1. `PrefillAdder` 四重预算状态机（页对齐、`CLIP_MAX_NEW_TOKENS = 4096`、中间块不预留输出、`OTHER` 仍可能已提交请求）、HRRN 防饥饿优先级与批内共享前缀去重算力节省；
  2. NanoFlow 全局三元代价模型（$`T_{\text{compute}}, T_{\text{mem}}, T_{\text{net}}, T_R`$）、SM 配额干扰重叠耗时与消融账本；
  3. TBO Decode 批量拐点（32 到 256 tok/GPU）、EPLB 贪心专家副本均衡、Prefill Context Parallel Zigzag 2×CP 零倾斜配对与 Decode CP 全局 `logsumexp` 精确无损合并；
  4. TVM FFI 符号维度与 CUDA Stream 透传检查器，以及 SGLang 三组 `entry_points` 环境变量门控与延迟加载注册表。
- `test_sgl30.py`：9 个单元测试。

## 运行命令

```bash
python3 test_sgl30.py -v
python3 sim_nanoflow_scheduler.py
```
