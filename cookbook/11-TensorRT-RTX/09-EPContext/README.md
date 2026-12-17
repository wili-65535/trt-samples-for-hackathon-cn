# RTX EPContext

这个范例用 TensorRT-RTX 作为 ONNX Runtime 的插件 EP，在 RTX GPU 上编译一个小型 MatMul + Relu 模型。CUDA 13 环境可从本目录安装隔离依赖，再运行。

```bash
python3 -m pip install --no-deps --target output/deps onnxruntime==1.27.0 onnxruntime-ep-nv-tensorrt-rtx==0.5.1 onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.1
python3 main.py
python3 main.py --weightless
```

隔离目录仅供本范例使用，保留环境原有的 ONNX Runtime。示例需要基础环境中的 NumPy 和 ONNX。缺少可选插件时，脚本输出跳过原因。插件成功注册后，编译或数值错误会使脚本失败。

默认模式编译外置和内嵌两种 EPContext，分别在新进程中加载源模型和两种产物，与 NumPy 逐值对照。CPU fallback 和 CUDA Graph 都关闭。验证后的文件保存在 `output/models/`。

`--weightless` 对比普通与剥离的内嵌产物，核对 `ep_refit_table` 和保留的 initializer，再在原始 ONNX 所在的临时目录释放后重载并校验。这个小图的 payload 在剥离模式下更大。 [上游 weightless 技术说明](https://nvidia.github.io/TensorRT-RTX-EP-ABI/technical-notes.html)

参考 [RTX EP 安装文档](https://nvidia.github.io/TensorRT-RTX-EP-ABI/installation.html)和[上游 EPContext 例子](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56/examples/cxx/40_ep-context)。

