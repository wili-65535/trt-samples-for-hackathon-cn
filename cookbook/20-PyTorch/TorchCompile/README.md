# TorchCompile

在固定 batch 16 的 FP32 MNIST CNN 上，对比 eager、Inductor 默认模式、`reduce-overhead` 和
`max-autotune`。三种编译模式都用 `fullgraph=True` 和静态形状，分别核对分类概率和 Top-1 标签。

```bash
python3 main.py
```

每个模式在独立进程内运行，使用各自的新建 Inductor 和 Triton 本地缓存目录。首调用时间在
CUDA 上下文初始化及 eager 参考计算之后测量。稳态延迟取十次预热后 30 次同步请求的中位数。
计时结束后另用 profiler 统计一次请求的 CUDA kernel 事件，显存指标为该过程 PyTorch CUDA
allocator 的峰值分配量。吞吐或端到端服务延迟需要在相应场景重新测量。

程序还让 `dynamic=False`、`dynamic=None` 和 `dynamic=True` 处理同一批量序列
`4, 8, 4, 12, 8, 16`。分别观察静态特化、自动动态化和首次编译即尝试动态化的行为。
日志记录每次推理后的累计编译次数，计数口径是 Dynamo 调用 Inductor 后端的次数。
每次推理都与 eager 核对输出。参见 [PyTorch 动态形状说明](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html)。

统一 runner 以数值一致为通过条件。一次冷启动、单个模型的提速或退化属于实测结果。
参见 [torch.compile 模式](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
和 [编译性能分析](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html)。
