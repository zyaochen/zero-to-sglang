# SGL-26 Qwen4-35B-A3B 部署规划

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-sglang/blob/main/colab/26-qwen4-35b-a3b-deploy.ipynb)　CPU 规划器和单元测试可以直接在 Colab 里跑。

对应文档：[book/26-qwen4-35b-a3b-deploy.md](../book/26-qwen4-35b-a3b-deploy.md)（SGL-26｜实战｜Qwen4-35B-A3B：NVFP4、PLE 放置与 DFlash2 投机部署）。

验证基线：SGLang 主干 `13e05b5400`（2026-12-11），发行版 `v1.0.0`；官方镜像 `lmsysorg/sglang:qwen4`。`plan.py` 只用标准库，不依赖 GPU、torch 或 sglang 本体。

| 文件 | 运行环境 | 内容 |
|---|---|---|
| `plan.py` | CPU | 显存与主机 RAM 分账、PLE 默认卸载判定、BF16 主 KV + FP8 Indexer 与 GDN 状态双池配比、各卡型命令生成与 Cookbook 实测对照 |
| `test_plan.py` | CPU | 12 个单元测试，钉死 config.json 常量、HF safetensors 字节、PLE 卸载策略与命令参数 |
| `smoke.py` | GPU（对着运行中服务） | 关思考（`reasoning_effort="off"`）、思考分流、Qwen4 XML 工具调用三项冒烟 |
| `bench.sh` | GPU（对着运行中服务） | 对齐 Cookbook §2.7 的 8192 进 1024 出压测脚本（输出写进 `results/`，已被 `.gitignore` 忽略） |

## 运行

```bash
cd zero-to-sglang/26-qwen4-35b-a3b-deploy
python3 plan.py --gpu h200 --quant bf16 --strategy mtp
python3 plan.py --gpu rtx-pro-6000 --quant nvfp4 --strategy dflash2
python3 plan.py --gpu rtx5090 --quant nvfp4 --strategy mtp
python3 plan.py --cookbook
python3 -m unittest test_plan -v
```
