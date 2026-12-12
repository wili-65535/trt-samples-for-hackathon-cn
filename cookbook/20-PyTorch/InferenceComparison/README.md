# Inference Comparison

在同一门控残差网络上对比 eager、torch.compile、AOTInductor 及三者的 CUDA Graph 路径。模型含六层逐元素门控块、中间的 4096→512→4096 稠密瓶颈和一个分类头。各路径使用相同的 FP32 权重和两个 batch 16 输入，逐样本对照 Top-1。

```bash
python3 main.py
```

AOTInductor 在独立进程打包一次，两条 AOTI 路径加载同一包。每条推理路线使用新进程和独立缓存。eager 和 AOTI 手动 capture，AOTI 加载器及权重在 replay 期间保持存活。两个 torch.compile 路径只切换 `triton.cudagraphs`，由 Inductor 管理 capture。测量后用 profiler 核对 CUDA Graph launch。

一次性开销分别报告导出、打包、加载、首调用和 capture 或预热录制。稳态 p50/p95 都包含单请求末尾同步。预置输入测试复用同一 GPU 张量，交替请求测试传入不同的 GPU 张量，包含各路径为此必须执行的缓冲区拷贝。参见 [CUDA Graph](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) 和 [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。
