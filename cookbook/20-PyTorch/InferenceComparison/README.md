# Inference Comparison

对比 eager、`torch.compile`、AOTInductor 及三者的 CUDA Graph 路径。各路径使用与 `TorchCompile`
相同的 BF16 [MnistGatedGemm](../utils.py)，把 MNIST 卷积前端接到门控残差块和稠密 FFN。
输入为两组 batch 16 的 `N×1×28×28` 张量。与 eager 对照时，FP32 概率使用 `rtol=0.03, atol=0.005`，
Top-1 必须完全一致。对两个请求分别保存一份概率，确认 replay 随输入变化。

```bash
python3 main.py
```

AOTInductor 在独立进程打包一次，两条 AOTI 路径加载同一包。每条推理路线使用新进程和独立缓存。eager 和 AOTI 手动 capture，AOTI 加载器及权重在 replay 期间保持存活。两个 torch.compile 路径只切换 `triton.cudagraphs`，由 Inductor 管理 capture。测量后用 profiler 核对 CUDA Graph launch。

一次性开销分别报告导出、打包、加载、首调用和 capture 或预热录制。稳态 p50/p95 都包含单请求末尾同步。预置输入测试复用同一 GPU 张量，交替请求测试传入不同的 GPU 张量，包含各路径为此必须执行的缓冲区拷贝。参见 [CUDA Graph](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) 和 [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。

## SM120 实测

RTX PRO 5000 Blackwell，batch 16，稳态 P50 / P95 的单位为 ms。

| 路线 | 预置输入 P50 / P95 | 交替请求 P50 / P95 | CUDA Graph launch |
| --- | ---: | ---: | ---: |
| Eager | 0.534 / 0.597 | 0.537 / 0.574 | 0 |
| Eager + CUDA Graph | 0.242 / 0.243 | 0.244 / 0.247 | 1 |
| torch.compile | 0.213 / 0.231 | 0.211 / 0.228 | 0 |
| torch.compile + CUDA Graph | 0.160 / 0.173 | 0.157 / 0.169 | 1 |
| AOTInductor | 0.146 / 0.153 | 0.146 / 0.164 | 0 |
| AOTInductor + CUDA Graph | 0.108 / 0.109 | 0.111 / 0.113 | 1 |

[完整测试日志](../../tests/output-sm120/20-PyTorch/InferenceComparison/log-main.py.gated-gemm.log)
