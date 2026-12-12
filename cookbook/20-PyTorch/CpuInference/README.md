# CPU Inference

在 CPU 上比较固定 batch 16 的 MNIST CNN。分别为 1 和最多 4 个 intra-op 线程启动新进程，对照 eager 与 CPU Inductor，校验分类概率和标签。

```bash
python3 main.py
```

需要可用于 PyTorch CPU Inductor 的 C++ 工具链。每个进程使用自己的编译缓存，单列首次编译和执行，用 `torch.utils.benchmark.Timer` 测稳态中位数。参见 [PyTorch Benchmark 工具](https://docs.pytorch.org/docs/stable/benchmark_utils.html)。
