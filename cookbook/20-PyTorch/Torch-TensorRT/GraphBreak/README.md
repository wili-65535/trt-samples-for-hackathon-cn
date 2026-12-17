# Torch-TensorRT 分区边界与混合 AOTI 部署

运行 `python3 main.py`。用 `torch_executed_ops` 把小模型中间的 `sin` 留给 PyTorch，两侧分别由 TensorRT 编译。Torch-TensorRT Debugger 把 FX 图和 engine layer info 写入 `output/debug/`，`partitions.txt` 标出分区和含 `sin` 的子图。这里展示的是导出后的 backend 分区边界，Dynamo 仍可导出完整的源图。

随后把混合图保存到 `output/hybrid.pt2`。新 Python 进程和独立 C++ 程序加载同一份包，对 batch 2、7 和 eager 参考做数值校验。C++ 链接 `libtorchtrt_runtime.so` 以注册 TensorRT operator。需要 PyTorch、Torch-TensorRT、CMake、C++ 编译器、pydot 和 Graphviz。

[Debugger 上游例子](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/debugger_example.py) · [混合 AOTI 上游例子](https://github.com/pytorch/TensorRT/tree/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/torchtrt_aoti_example)
