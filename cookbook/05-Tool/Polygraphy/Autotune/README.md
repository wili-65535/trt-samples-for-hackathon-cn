# 按实测选择 TensorRT 插件替换

运行 `python3 main.py`。用 Polygraphy 匹配 Add→Relu，保存 YAML，再按同一个 YAML 强制重写一次。TensorRT 解析后检查定制插件确实参与构图，执行结果与 ONNX Runtime 对照。后续用 10% 改善门槛决定是否在最终图里保留插件。

本机 Polygraphy 0.53.4 的 `plugin autotune` 仍会访问已删除的 `EXPLICIT_BATCH`。遇到这条具体诊断时，范例在 CUDA stream 上比较已做数值校验的原图和插件图，并写出所选图和报告。强制替换与最终图均独立做数值对照。

[上游 Polygraphy 插件 autotune 流程](https://github.com/NVIDIA/TensorRT/tree/2547f7a85016b6c42ce4e02d6a844652f16ef891/tools/Polygraphy/examples/cli/plugin_autotuner/01_cli_demo)
