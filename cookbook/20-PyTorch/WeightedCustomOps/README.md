# 在 PyTorch 模型中使用自定义 Triton 与 CUDA 算子

进入本目录运行 `python3 main.py`。`output/` 保留 CUDA 扩展的构建文件和 `.so`、编译缓存、导出归档、AOTI 包以及用于加载验证的数据。重跑前清理该目录。构建扩展需要 nvcc、Ninja 和与 PyTorch 兼容的 C++ 工具链。脚本默认使用当前 GPU 的 CUDA 架构，已经设置 `TORCH_CUDA_ARCH_LIST` 时沿用该值。

## 从 ATen 到手写 Triton

[Triton 内核](triton_kernel.py)实现 `x * sigmoid(gate) + residual`。先对照 eager ATen、Inductor 生成的融合内核和手写 Triton，再用 `fullgraph=True` 编译包含注册算子的函数，并与 eager 核对。输入使用长度为 1,000,003 的一维连续 FP32 张量，覆盖末尾不满一个 block 的掩码。日志记录各路线预热后 100 次调用的总耗时。[PyTorch 自定义 Triton 内核教程](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html)

## 在模型中使用带权重的算子

模型先把输入投影到 67 个通道，再调用自定义算子计算 `y[n, c] = x[n, c] * weight[c] + bias[c]`，最后用 SiLU 和线性层产生 11 维输出。`weight` 和 `bias` 是模型上的 `nn.Parameter`，通过张量实参传给算子。三种实现共用同一份 `state_dict`。本例用通道仿射简化内核代码，实际模型可以用同样的注册方式传入矩阵权重或其他张量参数。

| 实现 | 需要提供的接口 |
| --- | --- |
| ATen 参考 | 直接用已有的乘法和加法，用作前向和梯度的对照。 |
| [Triton](operators.py) | `triton_op` 注册算子名和 schema，`wrap_triton` 在捕获时暴露手写 kernel 调用。输出在 Python 实现中按输入 metadata 分配。 |
| [纯 CUDA](weighted_cuda.cu) | `TORCH_LIBRARY` 声明 schema，`TORCH_LIBRARY_IMPL(..., CUDA, ...)` 注册本地 CUDA 实现，Python 通过 `torch.ops` 调用。注册 `register_fake` 提供输出的 shape、dtype、device 与布局，编译器因此可以保留本地算子调用。 |

两种自定义实现都用 `register_autograd` 显式定义梯度，梯度公式由 PyTorch 张量运算实现。脚本在 eager 和 `torch.compile(fullgraph=True)` 下检查输入和所有模型参数的梯度。内核支持同一 CUDA 设备上的连续 FP32 张量。本例用 13×67 个元素覆盖尾块掩码。 [Triton 自定义内核](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html) · [C++ 和 CUDA 自定义算子](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)

## 编译与部署

`torch.compile(fullgraph=True)` 要求捕获期间无 graph break。编译 Triton 实现时，Inductor 可以看到 `wrap_triton` 的 kernel 调用。C++/CUDA 实现则通过 dispatcher 调用，Inductor 可继续编译前后的 PyTorch 运算。Fake 实现只提供 metadata，运行时仍执行 CUDA kernel。 [torch.library](https://docs.pytorch.org/docs/stable/library.html)

`torch.export` 的测试打印 FX 图里的自定义算子目标，再把图和参数保存到文件并重新加载。导出的图仍需对应的算子注册。旧式 TorchScript 的 trace 和 script 也各自保存后加载，脚本的两条验证路线都在已经完成算子注册的进程里运行。 [TorchScript 兼容性范例](../TorchCompile/README.md#torchscriptdeprecated)

AOTI 先导出、打包，再在一个新的 Python 进程从文件加载。Triton 路线测试只加载 AOTI 包，CUDA 路线先用 `torch.ops.load_library()` 加载本地算子的 `.so`，再打开包。需要一起部署该原生库，并匹配目标环境的 LibTorch、CUDA 和 GPU 架构。运行时只前向推理，因此不需要重新注册 Python fake 或 backward。 [AOTInductor 文档](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html)

## CUDA Graph

本例分别在 eager、`torch.compile` 和已加载的 AOTI 包外层手动做 capture 与 replay。每次将请求拷贝到同一个静态输入缓冲区，保留 kernel、权重、静态输出及 AOTI loader 的生命周期。两个不同的输入交替运行，防止只验证到捕获时的输出。

原生 CUDA 实现使用 PyTorch 张量分配器，在输入设备的当前 CUDA stream 上启动 kernel，创建 CUDA 扩展和预热都发生在 capture 之前。另用 `torch.compile(mode="reduce-overhead")` 测试 Inductor 的自动 CUDA Graph。程序报告 profiler 观测到的 CUDA Graph launch 次数，用于区分数值通过与实际启用 replay。 [CUDA Graph 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) · [Inductor CUDAGraph Trees](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)

## SM120 实测矩阵

RTX PRO 5000（SM120）、PyTorch `2.14.0a0+b2c75dd062.nv26.09`、CUDA 13.4。两种实现都与 ATen 参考对照，前向用两个不同输入，反向核对输入和所有参数的梯度。

| 路线 | Triton 自定义算子 | C++/CUDA 自定义算子 |
| --- | --- | --- |
| eager 前向与反向 | 通过 | 通过 |
| `torch.compile(fullgraph=True)` 前向与反向 | 通过 | 通过 |
| `torch.export` 保存后加载 | 通过，保留自定义算子名 | 通过，保留自定义算子名 |
| TorchScript trace / script 保存后加载 | 两条都通过 | 两条都通过 |
| AOTI 新进程加载 | 通过，运行进程加载包 | 通过，运行进程先加载算子库 |
| eager / torch.compile / AOTI + 手动 CUDA Graph | 三条都通过 | 三条都通过 |
| torch.compile `reduce-overhead` | 通过，观测到 graph launch | 通过，观测到 graph launch |

[SM120 合并后的测试日志](../../tests/output-sm120/20-PyTorch/WeightedCustomOps/log-main.py.merged-triton.log)

## ONNX 与 Torch-TensorRT 补充检查

同一个 `ExportedProgram` 的自定义节点进入其他后端时，需要对应的转换规则。两种实现直接导出 ONNX 都因缺少 lowering 失败。用 `custom_translation_table` 把该算子翻译成标准 `Mul` 和 `Add` 后，两份 ONNX 都通过 ONNX Runtime CPU 数值对照。对于矩阵乘法、归一化等可用标准 ONNX 表达的自定义算子，也可以用同样的接口描述等价计算。 [ONNX 导出器](https://docs.pytorch.org/docs/stable/onnx_export.html)

```python
from onnxscript import opset18

def lower_affine(x, weight, bias):
    return opset18.Add(opset18.Mul(x, weight), bias)

operator = torch.ops.cookbook_weighted_cuda.affine.default
torch.onnx.export(
    exported,
    (),
    "model.onnx",
    dynamo=True,
    custom_translation_table={operator: lower_affine},
)
```

本机 Torch-TensorRT 的严格整图编译也拒绝了两个自定义节点。允许回退时，两份图各通过两个 TensorRT 子引擎和一个执行自定义算子的 PyTorch CUDA 子图完成推理。要在 TensorRT 引擎里执行该算子，可以提供 converter，将等价计算转换成 TensorRT 层，或接入 TensorRT plugin。 [转换检查日志](../../tests/output-sm120/20-PyTorch/WeightedCustomOps/log-backends.log) · [Torch-TensorRT 自定义 Kernel Plugin 范例](../Torch-TensorRT/CustomKernelPlugin/README.md) · [Torch-TensorRT 转换支持](https://docs.pytorch.org/TensorRT/user_guide/compilation/unsupported_ops.html)
