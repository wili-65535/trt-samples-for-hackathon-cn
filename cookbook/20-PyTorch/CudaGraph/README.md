# CUDA Graph

在固定形状的门控残差网络上，演示侧流预热、capture 和 replay。两个不同输入分别复制到同一个 GPU 输入缓冲区，再执行 replay。每次 Top-1 均与对应的 eager 输出核对。

```bash
python3 main.py
```

日志分别记录 capture 和 100 次稳态 replay 的累计耗时。计时前输入缓冲区已填充，计时末尾包含一次 CUDA 同步。输出缓冲区会被下次 replay 更新，跨请求保留结果时需要另存。参见 [PyTorch CUDA Graph 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)。
