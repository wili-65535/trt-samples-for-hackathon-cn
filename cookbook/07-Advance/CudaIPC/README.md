# CUDA 跨进程共享设备内存

运行 `python3 main.py`。父进程分配含两段缓冲区的 CUDA 内存，通过 Pipe 传递内存句柄和就绪事件句柄。子进程映射分配，等待就绪事件，在设备上把第一段复制到第二段，再返回完成事件。父进程等待完成事件，从锁页主存检查回读结果，并确认子进程关闭映射后释放分配。使用 Linux CUDA IPC，两进程访问同一张 GPU。

[CUDA IPC](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html)
