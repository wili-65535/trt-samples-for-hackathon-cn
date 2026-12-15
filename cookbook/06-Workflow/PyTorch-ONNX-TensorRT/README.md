# Workflow of pyTorch -> ONNX -> TensorRT

+ A workflow of: export trained model from pyTorch to ONNX, parse ONNX in TensorRT, build TensorRT engine and do inference.

+ Steps to run.

```bash
python3 main.py
```

+ The process of build and export a ONNX model is inside `00-Data/get-model-part1.py`.

+ The Python example builds the FP32 ONNX model and the INT8 QAT model with explicit Q/DQ nodes.
+ The C++ example builds and runs the FP32 ONNX model.

```bash
cd C++
make clean && make
./main.exe
```
