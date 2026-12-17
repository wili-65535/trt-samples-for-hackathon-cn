# ORT CUDA EP 与 TensorRT 共用 GPU I/O

运行 `python3 main.py`。

TensorRT、ORT、TensorRT 三个阶段共用一条 CUDA stream，两块 GPU 中间缓冲区直接绑定给各自的生产者和消费者。ORT 禁用 CPU fallback，使用 `user_compute_stream` 和 `run_with_iobinding`。ORT profile 确认 Mul 在 CUDA EP 执行。

预热后把设备常驻流水线与显式上传、回读的正对照分别放进 PyTorch profiler 的 CUPTI 捕获窗口。检查传输次数和端到端输出。ONNX 与 JSON traces 都写入 `output/`。

需要与运行环境 CUDA 主版本一致的 ORT GPU wheel。推荐容器基于 CUDA 13，旧的 PyPI CUDA 12 wheel 可通过下述命令为此例单独安装 CUDA 13 版。脚本优先从该目录加载 ORT。

```bash
python3 -m pip install --no-deps --target output/ort-cu13 'onnxruntime-gpu==1.27.0'
```

[上游参考](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
