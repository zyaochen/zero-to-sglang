# 27-multimodal-vlm

SGL-27《多模态 VLM 推理：视觉编码预算、Radix 图像前缀树与混合分块调度》的配套 CPU 模拟器与单元测试。

## 版本基线

- 对应 SGLang 主干提交 `13e05b5`（发行版 `v1.0.0`）
- 纯 Python 标准库实现，零第三方依赖，可在任意 CPU 环境或 Colab 运行

## 文件说明

| 文件 | 说明 | 运行环境 |
|---|---|---|
| `sim_vlm_radix.py` | 图像内容哈希 `pad_value` + 按页索引的 `MultimodalRadixCache`、ViT 激活峰值与混合 GDN 双账本、`PrefillAdder` 视觉分块预算仿真、三类多模态业务端到端对比 | CPU |
| `test_vlm_radix.py` | 17 个单元测试，覆盖动态分辨率 token 换算、URL 轮换不变性、按页防冲突分裂、引用计数加锁驱逐、双池比例迁移与分块 ITL/TTFT 权衡 | CPU |

## 快速运行

```bash
# 运行全部四个仿真场景
python3 sim_vlm_radix.py --scenario all

# 按单个场景运行
python3 sim_vlm_radix.py --scenario radix
python3 sim_vlm_radix.py --scenario budget
python3 sim_vlm_radix.py --scenario chunk
python3 sim_vlm_radix.py --scenario workload

# 运行单元测试
python3 -m pytest -q test_vlm_radix.py
```
