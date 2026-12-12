# Triton Kernel

实现 `x * sigmoid(gate) + residual`。对照 eager ATen、Inductor 生成的融合内核和手写 Triton。示例用长度不能整除 block 大小的一维连续 FP32 输入检查尾部掩码。

```bash
python3 main.py
```

手写内核通过 `torch.library.triton_op` 注册，另验证它可以进入 `fullgraph=True` 的编译路径。各条路线都与 eager 核对输出。参见 [用户自定义 Triton 内核](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html)。
