# 更新 CUDA Graph 的请求缓冲区

运行 `python3 main.py`。TensorRT context 始终绑定同一组设备地址，捕获成子图。父图用两个显式 DtoD memcpy 节点连接请求缓冲区和固定缓冲区。

只实例化一次父图。每个请求用 `cudaGraphExecMemcpyNodeSetParams1D` 更新两个节点的请求端地址，再 launch 并逐元素核对 ReLU。共验证三对请求缓冲区。

[CUDA Graph Update](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#updating-instantiated-graphs)
