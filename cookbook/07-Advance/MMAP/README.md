# NumPy 普通加载和只读 mmap 加载

运行 `python3 main.py`。两个独立进程分别用普通 `numpy.load` 和 `numpy.load(mmap_mode="r")` 打开同一个 16 MiB 的 `.npy` 文件。两路都用 cuda-python 把整个数组复制到设备，并回读四行校验 GPU 数据。

脚本在打开后和上传后各记录一次进程 RSS。普通加载会先分配并填充 NumPy 数组。只读 mmap 把文件映射到地址空间，上传读取整个数组时才访问全部文件页。
