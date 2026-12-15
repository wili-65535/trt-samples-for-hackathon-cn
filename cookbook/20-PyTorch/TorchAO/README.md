# PyTorch 混合精度与 TorchAO

用同一组权重和输入对照一个 `4096 × 4096` Linear。在单卡上比较 AMP、TF32、显式 BF16 和 TorchAO 量化。输入 batch 为 16。

```bash
python3 main.py
```

| 路线 | 改变的精度 | 数值对照 |
| --- | --- | --- |
| `torch.autocast` FP16 / BF16 | 保留原 FP32 权重和输入，按算子选择执行精度。 | FP32 eager |
| 允许 TF32 的 FP32 matmul | `torch.set_float32_matmul_precision("high")` 允许 CUDA 使用较低精度计算 FP32 矩阵乘，张量仍是 FP32。 | FP32 eager |
| 显式 BF16 | 将权重和输入转成 BF16，并分别测 eager 和 `torch.compile`。 | FP32 eager 和 BF16 eager |
| TorchAO INT8 weight-only | 量化权重，输入和输出保持 BF16。 | BF16 eager |
| TorchAO FP8 动态量化 | 权重存为 FP8，Linear 执行时动态量化激活，输出为 BF16。 | BF16 eager |

两条 TorchAO 路线分别测 eager 与 `torch.compile`，并报告输出相对 L2 误差及参数的 CUDA 活跃分配增量。两种执行方式分别与 BF16 对照，也用相对 L2 互相核对，以容纳量化舍入差异。FP8 路线需要 SM89 或更新的 GPU，以及支持对应配置的 TorchAO 构建。

基准在独立进程中运行，清除外部 TF32 覆盖。每条路线预热后测 30 次调用的总耗时，末尾同步一次。AMP 的预热和计时共用 autocast 上下文。权重转换、量化和编译都在计时窗口之外。`output/` 保留编译缓存，重跑前清理。

`torch.amp.GradScaler` 用于 FP16 训练中的梯度缩放。本例是纯前向推理，直接用 autocast 即可。

[PyTorch AMP](https://docs.pytorch.org/docs/stable/accelerator/amp.html) · [CUDA 精度设置](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices) · [TorchAO 量化推理](https://docs.pytorch.org/ao/stable/workflows/inference.html)

[SM120 合并后的实测日志](../../tests/output-sm120/20-PyTorch/TorchAO/log-main.py.mixed-precision.log)
