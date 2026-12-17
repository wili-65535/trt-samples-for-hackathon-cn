# 连续批处理与 KV 槽位复用

运行 `python3 main.py`。生成的工件存入各例子的 output/。

一个 TensorRT engine 接收活跃请求组成的 batch。四个短请求在确定的轮次到达，退出后释放并清空 KV 槽位。脚本对照固定批和连续批的实际 engine 调用次数，并将每个请求的 token 序列与单请求 TensorRT 和 PyTorch eager 核对。模型使用固定容量 KV 张量，调度代码以 NumPy 管理 cache。

[公开上游参考](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/features/in-flight-batching.html)

Torch 导出动态批 ONNX，通过原生 TensorRT ONNX parser 解析。使用 `TRTWrapperV1` 配置 profile 和运行推理。不同 batch size 各用一个 context 并重复使用 I/O 缓冲区，共用同一个 engine。
