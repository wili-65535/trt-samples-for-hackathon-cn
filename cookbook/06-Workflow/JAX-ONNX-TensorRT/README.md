# Workflow of JAX -> ONNX -> TensorRT

+ A workflow of: train model in JAX, export model to ONNX through `jax2onnx`, parse ONNX in TensorRT, build TensorRT engine and do inference.

+ Use `python3 setup_environment.py --dev` from the cookbook root to install JAX, Flax, Optax and the isolated JAX2ONNX exporter.

+ Steps to run.

```bash
python3 main.py
```
