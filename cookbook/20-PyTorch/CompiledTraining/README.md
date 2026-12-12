# Compiled Training

用固定输入、标签以及相同的初始参数运行 eager 和 `torch.compile` 训练。一步包括清梯度、前向、交叉熵、反向和 SGD 参数更新。两条路径各跑 24 步，比较首步与末步 loss、末步梯度和更新后的参数。

```bash
python3 main.py
```

日志分别给出首步和预热后 20 步的累计耗时，计时末尾同步 CUDA。模型很小，耗时用于观察这次运行的编译和执行开销。参见 [PyTorch 编译训练教程](https://docs.pytorch.org/tutorials/intermediate/torch_compile_full_example.html)。
