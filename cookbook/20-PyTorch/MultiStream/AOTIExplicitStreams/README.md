# 单个 AOTI 包中的显式双流

进入本目录执行 `python3 main.py`。`ExplicitStreams.forward` 指定流和两个 CUDA event。程序分别为单流和显式双流生成一个 `.pt2` 文件，再加载比较。显式双流包只需要一次调用，由生成的 C++ wrapper 管理调用方流、辅助流和 event。

本机 AOTI wrapper 支持显式 `record_event()` 和 `wait_event()`。图内 `wait_stream()` 会报错。示例用 ATen 残差 GEMM，并对单流和双流都关闭 Inductor 的局部性重排与峰值显存重排。保留示例中的对象创建顺序，升级构建后用 GPU trace 或包内 C++ 源码检查分支与 event 是否仍绑定同一条流。兼容性说明见[多 stream 总览](../README.md)。
