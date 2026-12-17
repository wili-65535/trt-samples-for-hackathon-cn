# 07-Advance

+ Tool combinations of using TensorRT and other CUDA / pyTorch features.

## C++ Static Compilation

+ Static compilation the TensorRT engine into a executable file.

## Context Parallelism

+ Split one attention model across GPUs along the sequence axis, with the collectives inserted into the ONNX graph.

## CUDA graph

+ Use CUDA graph to solve launch bound issue (usually appear in small TensorRT engines).

## CUDA Graph with Multiple Streams

+ Combine CUDA graph with concurrent streams, where each thread owns its execution context.

## CUDA 内存池与跨流缓冲区释放

[CudaMemoryPool](CudaMemoryPool/README.md) 用 cuda-python 演示内存池分配、跨流消费和按事件归还。

## 用 CUPTI 计数 HtoD

运行 `python3 main.py`。脚本构建 ReLU plan，编译并运行 C++。同一个 TensorRT context 分别执行一次显式上传和一次 GPU 常驻输入。CUPTI 记录 HtoD 次数与字节，两路都逐元素校验输出。

## Empty Tensor

+ Zero-volume tensors, in the situations where they actually occur.

## Green Context

+ Give a TensorRT engine a fixed slice of one GPU's SMs, from inside the process.

## MIG (Multi-Instance GPU)

+ Why MIG gets a note rather than an example: from inside the process a slice is just a smaller GPU.

## Multi Context

+ Use multiple execution context to do inference.

## Multi Device

+ [MultiDevice](MultiDevice/README.md) loads one plan on each GPU in `PlanSharing`, shards a SwiGLU network across two GPUs in `MLP`, and transfers buffers in `BufferTransfer`.

## Multi Optimization Profile

+ Use multiple Optimization-Profile to do inference.

## Multi-Stream

+ Use one execution context with multiple CUDA stream.

## Multi Task

+ Serve several **different** engines at once, combining threads, streams, CUDA graphs and device pinning.

## ONNX 算子表示

运行 `python3 main.py` 导出两份 GQA 图，并用 ONNX checker 校验。

## Stream and Async

+ Example  to use pinned memory.

## TensorRT 上传、推理和回读流水线

运行 `python3 main.py`。

## 复用 TensorRT MNIST plan

运行 `python3 main.py`。用 cookbook 的 `build_mnist_network_trt` 构建 MNIST，记录网络实现、权重、profile、TensorRT 版本和设备。复用前校验 manifest、plan 哈希和可反序列化性。

## Resource Probe

+ How much GPU memory can you actually use, and in what order must you give it back?

## Safety

+ Safety mode is only for Drive Platform (QNX)，https://github.com/NVIDIA/TensorRT/issues/2156

## Subgraph

+ Use cases of parsing ONNX file with subgraph into TensorRT.

## TensorRT Graph Surgeon

+ Edit a parsed network at the **`INetworkDefinition`** level, between the ONNX parser and the builder.

## 本批新增范例

- [CudaGraph-2](CudaGraph-2/README.md) 为 CUDA Graph 回放更新显式 memcpy 节点的请求地址。
- [CudaIPC](CudaIPC/README.md) 在两个进程间共享设备分配和 CUDA event。
- [Decoder](Decoder/README.md) 演示 TensorRT decoder 的 prefill、续写、KV 前缀复用和投机、约束解码。
- [Decoder-DeadlineBatching](Decoder-DeadlineBatching/README.md) 用模拟到达时间验证批量上限和超时触发。
- [DLPackStreamHandoff](DLPackStreamHandoff/README.md) 在 PyTorch、CuPy 和 TensorRT 之间按流交接 GPU 数据。
- [MMAP](MMAP/README.md) 比较普通 NumPy 加载和只读 mmap 后上传到 GPU。
- [MoE](MoE/README.md) 验证有无 shared expert 的单卡和双卡路径。
- [OnnxruntimeTensorRTSeries](OnnxruntimeTensorRTSeries/README.md) 用同一条 CUDA 流和设备缓冲区串联 TensorRT 和 ONNX Runtime。
