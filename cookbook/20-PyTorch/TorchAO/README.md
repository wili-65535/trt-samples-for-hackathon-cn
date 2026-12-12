# TorchAO

以 BF16 Linear 为基线，使用 TorchAO 的 INT8 weight-only 量化，保持输入和输出为 BF16。对 BF16 与 INT8 模型各测 eager 和 torch.compile，比较模型参数实际占用的 GPU 分配、输出相对 L2 误差及预热后的耗时。

```bash
python3 main.py
```

需要与 PyTorch 构建兼容的 TorchAO。测量的是该 Linear 参数引起的 CUDA 活跃分配增量，以及预热后 30 次调用的累计耗时。参见 [TorchAO INT8 Weight-Only](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Int8WeightOnlyConfig.html)。
