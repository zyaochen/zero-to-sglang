# SGL-29 配套代码：推理确定性、逐层精度对齐与容量压测

纯 Python 3.10+ 标准库模拟器，无需 GPU 或额外依赖，直接验证 SGL-29 正文全部账本与算法：

- `sim_alignment_bench.py`：
  1. IEEE-754 浮点非结合性、归约顺序漂移与贪心解码 Top-1/Top-2 Margin 翻盘验证；
  2. Teacher Forcing 32 层二分定位首个精度放大层、联合数值与分布指标（`allclose`、相对 L2、余弦相似度、KL 散度、余量）以及量化「方案误差 vs 实现误差」两段拆解；
  3. 长上下文 KV 字节账、可审计过滤与线性插值百分位、双口径 Goodput 与并发扫描 Pareto 非支配前沿提取；
  4. 多 CUDA Stream 并发 Trace 区间并集归因（对照原始总和重复计费）与 MoE Padding 融合收益账本。
- `test_sgl29.py`：10 个单元测试。

## 运行命令

```bash
python3 test_sgl29.py -v
python3 sim_alignment_bench.py
```
