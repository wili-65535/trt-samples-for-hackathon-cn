# AOTInductor

用 `torch.export` 捕获 batch 范围为 1 到 16 的 FP32 MNIST CNN，再用 AOTInductor 打包。
独立 Python 进程和 LibTorch C++ 可执行文件使用同一包，在 batch 1、2、4、8、16 上
和保存的完整 eager 输出比对。

两种进程都显式设置 FP32 matmul 精度为 `highest` 并关闭 cuDNN TF32。分类概率使用相同的浮点容差，Top-1 标签要求精确一致。

需要可用的 CUDA PyTorch、对应的 CUDA 开发工具链、CMake 和支持 C++20 的编译器。
CMake 从当前 Python 安装定位同一套 LibTorch，并通过 `TORCH_CUDA_ARCH_LIST` 使用当前 CUDA 设备的架构。

```bash
python3 main.py
```

`main.py` 先导出并打包，再启动独立 Python 进程加载推理，最后调用 CMake 构建并运行 C++ 加载程序。
`model.pt2` 和每个 batch 的输入（`batch-*-x.bin`）、概率（`batch-*-prob.bin`）、标签（`batch-*-label.bin`）均保存在示例目录。
C++ 构建产物保存在 `build/cpp/`。
日志按阶段记录导出、打包、加载和各 batch 的同步推理耗时。
C++ 示例在调用包之前显式拦截越界 batch，实际部署也需要维持
输入 dtype、stride 和 shape 约定。参见 [AOTInductor 部署教程](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html)。
