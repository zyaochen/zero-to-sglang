# SGL-24 混合 GDN 模型离线账本

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-sglang/blob/main/colab/24-qwen-hybrid-deploy.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

对应文档：[book/24-qwen38-27b-deploy.md](../book/24-qwen38-27b-deploy.md)（SGL-24｜实战｜Qwen3.8-27B：混合 GDN 视觉模型的 SGLang 部署）。

本目录只包含能在 CPU 上算准的离线账本，不依赖 GPU、torch 或 sglang 本体：

| 文件 | 内容 |
|---|---|
| `plan.py` | 面向 Qwen3.8-27B 与 Qwen3.5-35B-A3B 两个混合 GDN 模型：输出 TP 头整除与安全集、GDN 状态槽 + 全注意力 KV 的双账容量与平衡配比、MoE 的 EP 专家分配；权重体积缺失时跳过容量估算，拒绝臆造数字 |
| `test_plan.py` | 17 个单元测试，结构数字锚定两份 `config.json` 与正文第 2、3、4 章算例 |

本目录不包含 `smoke.py` 和 `bench.sh`：在线冒烟和压测需要对着真实 GPU 服务执行（可复用 `../23-qwen32b-deploy/` 的 `smoke.py` 和 `bench.sh` 改造）。

## 运行

```bash
cd zero-to-sglang/24-qwen-hybrid-deploy
# Qwen3.8-27B 稠密：双账容量，开 EAGLE 时平衡配比随报告打印
python3 plan.py --model qwen3.8-27b --gpu h20-96 --avg-len 9216 --spec eagle
python3 plan.py --model qwen3.8-27b --gpu h200 --avg-len 9216 --spec eagle
# Qwen3.5-35B-A3B MoE：TP 整除 + EP 专家分配（EP8 时 256 专家每 rank 32 个）
python3 plan.py --model qwen3.5-35b-a3b --gpu h200 --ep 8
python3 -m unittest test_plan -v          # 17 个用例
```
