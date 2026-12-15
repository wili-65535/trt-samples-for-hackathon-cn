# Workflow of Paddlepaddle -> ONNX -> TensorRT

+ A workflow of: export trained model from Paddlepaddle to ONNX, parse ONNX in TensorRT, build TensorRT engine and do inference.

+ Run `python3 setup_environment.py --dev` from the cookbook root to install PaddlePaddle and its isolated Paddle2ONNX exporter.

+ Steps to run.

```bash
python3 main.py
```
