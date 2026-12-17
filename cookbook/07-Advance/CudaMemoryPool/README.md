# CUDA 内存池与跨流缓冲区释放

运行 `python3 main.py`。生产流用 CUDA 填充不同长度的缓冲区，回读流等待生产完成后将数据拷回锁页主存。对比普通 `cudaMalloc` 与自建池的 `cudaMallocFromPoolAsync`，逐字节检查六次回读。

内存池路径在生产流等待回读事件后调用 `cudaFreeAsync`，确保最后一个跨流使用者完成后才归还缓冲。输出包括池的使用峰值、归还后的使用量和 trim 后的保留量。范例只依赖 cuda-python 与 Python 标准库。

[CUDA Stream-Ordered Allocator](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)
