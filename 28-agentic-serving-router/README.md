# 28-agentic-serving-router

SGL-28《Agentic Serving 与前缀感知路由：SGLang Router、会话亲和与分支 KV 复用》的配套 CPU 模拟器与单元测试。

## 版本基线

- 对应 SGLang 主干提交 `13e05b5`（发行版 `v1.0.0`）与 `sgl-router`（Rust 路由层）
- 纯 Python 标准库实现，零第三方依赖，可在任意 CPU 环境或 Colab 运行

## 文件说明

| 文件 | 说明 | 运行环境 |
|---|---|---|
| `sim_sgl_router.py` | 路由侧近似 Radix 树、`balance_abs_threshold` + `balance_rel_threshold` 双阈值动态切道、8 节点两级（GPU + HiCache）Agent 集群回放、并行分支零拷贝共享算账与工具停顿盈亏平衡模型 | CPU |
| `test_sgl_router.py` | 16 个单元测试，覆盖近似 Radix 树 LPM 匹配与过期驱逐、GPU→HiCache 下沉回拉、链式哈希防跨前缀误命中、热点雪崩防护、双阈值退化与二次注意力盈亏拐点 | CPU |

## 快速运行

```bash
# 运行全部四个仿真场景
python3 sim_sgl_router.py --scenario all

# 按单个场景运行
python3 sim_sgl_router.py --scenario router
python3 sim_sgl_router.py --scenario threshold
python3 sim_sgl_router.py --scenario branch
python3 sim_sgl_router.py --scenario hicache

# 运行单元测试
python3 -m pytest -q test_sgl_router.py
```
