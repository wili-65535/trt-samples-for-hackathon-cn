# Precision and Layout

对同一个 FP32 MNIST CNN 分别运行 NCHW、channels_last、channels_last + TF32 和 channels_last + FP16 autocast。模型权重与输入来自同一组数据。布局转换在计时前完成，比较三种设置的概率误差和 Top-1。

```bash
python3 main.py
```

基准在新进程中运行，清除容器强制 TF32 的覆盖变量。TF32 路线允许矩阵乘法和 cuDNN 使用 TF32，AMP 路线在预热和计时期间共用 autocast 上下文。日志记录 30 次调用的累计耗时，包含末尾同步。参见 [Channels Last 教程](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html) 和 [CUDA 精度设置](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)。
