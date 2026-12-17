# 复用 TensorRT MNIST plan

运行 `python3 main.py`。用 cookbook 的 `build_mnist_network_trt` 构建 MNIST，记录网络实现、权重、profile、TensorRT 版本和设备。复用前校验 manifest、plan 哈希和可反序列化性。

脚本依次测试首次构建、相同条件命中、训练权重切换为确定性随机权重、profile 变化和 plan 损坏。每一步都用 `TRTWrapperV1` 执行 TensorRT 推理并校验输出。plan 和 manifest 放在 `output/`。

[上游 TensorRT-RTX engine metadata](https://github.com/NVIDIA/TensorRT-RTX/blob/cbffacf00c7d681bb31793e5413463e836af10d3/demo/utils/engine_metadata.py)
