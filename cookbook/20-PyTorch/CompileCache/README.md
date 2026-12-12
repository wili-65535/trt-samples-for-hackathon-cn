# Compile Cache

两个进程使用各自的新建 Inductor 和 Triton 缓存目录。第一个进程执行 `torch.compile` 并序列化缓存，第二个进程加载缓存，再对同一个模型和输入调用 `torch.compile`。两次都核对 Top-1，第二次检查实际缓存命中。

```bash
python3 main.py
```

日志单列恢复缓存和首次调用的耗时，首次调用的计时包含 `torch.compile` 和 CUDA 同步。CUDA 初始化及 eager 参考推理在计时前完成。临时目录随程序退出清理。参见 [PyTorch 编译缓存](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html)。
