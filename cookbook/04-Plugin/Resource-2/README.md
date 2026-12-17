# Resource-2

运行 `python3 main.py`。用 BasicExample 的 PluginV3 骨架在内存中构建两个 plan，再加载三个 engine。两个 context 共享同一份 GPU 权重，第三个使用另一份权重。

`IPluginResource` 按设备和权重值区分分配。逐一销毁 context 和 engine，检查最后一个引用释放后才归还 GPU 分配，同时校验仍在运行的 context 的结果。需要 CUDA 编译器和 TensorRT 开发库，可执行文件写入 `output/`。 [网络内共享资源的范例](../Resource/README.md)
