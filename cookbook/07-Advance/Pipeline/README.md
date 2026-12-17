# TensorRT 上传、推理和回读流水线

运行 `python3 main.py`。

在一个 context 上比较同流执行与三条流执行。两个 slot 分别持有 GPU 输入和输出。上传流等 input-consumed 再覆盖同一个 slot 的设备输入，推理流等上一次回读完成再覆盖设备输出。页锁定的主机输入和输出保留到测量结束。CUDA event 粗测拷贝与推理区间的交叠，比较全部 12 个结果与 eager。两类拷贝的交集分别累计。

[公开上游参考](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/ExecutionContext.html)
