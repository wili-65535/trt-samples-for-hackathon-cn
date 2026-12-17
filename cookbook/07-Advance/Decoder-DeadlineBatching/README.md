# 非生成任务的限时动态批处理

运行 `python3 main.py`。用确定性的到达时间运行一个本地请求队列。队列满四条时立即提交，最早请求等满 3 ms 时提交当前批次。TensorRT 动态 profile 支持 1 到 4 个输入，并将输出按原请求 ID 分发。验证 12 个请求的批次触发顺序，逐请求与 NumPy 参考对照。

队列等待来自模拟时钟。每个批次的 engine 执行在 GPU 上完成。

[早期 TensorRT Laboratory batching 范例](https://github.com/NVIDIA/tensorrt-laboratory/tree/33b6fdf2935cd49944ae7d16601cc58f6199cd49/examples/03_Batching)
