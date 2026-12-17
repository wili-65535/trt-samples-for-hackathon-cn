# Torch-TensorRT 的数据依赖输出

运行 `python3 main.py`。对相同形状的输入执行 `torch.nonzero`。Torch-TensorRT converter 请求输出 allocator，实际输出行数由输入数据决定。分别测试混合输入和全零输入，检查返回的索引与 PyTorch 相同。
