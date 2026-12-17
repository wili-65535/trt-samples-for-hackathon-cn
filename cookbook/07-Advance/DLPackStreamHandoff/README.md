# DLPackStreamHandoff

运行 `python3 main.py`。需要与当前 CUDA 主版本匹配的 CuPy。可以装在环境中，也可以装在该例子的 `output/deps`。CUDA 13 对应 cu13 wheel。Torch→CuPy 通过 DLPack 协商非默认流，CuPy 和 TensorRT 在同一条流处理设备指针。之后用 CUDA event 将结果交给第三条流上的 Torch。两次 DLPack import 均验证了设备指针相同，原始 buffers 保留到最后一个消费者完成。

[DLPack 数据交换](https://data-apis.org/array-api/latest/design_topics/data_interchange.html)
