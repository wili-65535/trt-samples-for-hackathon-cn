# Attention Backend

用同一组 FP16 Q、K、V 对比 SDPA 的 Math 和 FlashAttention。序列长度取 128 与 512，两种长度分别测无 mask 和 causal mask。每次显式指定一个后端，借 profiler 查看实际调用的 ATen 算子，并校验输出误差。

```bash
python3 main.py
```

输出是预热后 30 次调用的累计耗时，末尾同步 CUDA。设备和 PyTorch 构建需要提供 FlashAttention。参见 [SDPA 后端选择](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html)。
