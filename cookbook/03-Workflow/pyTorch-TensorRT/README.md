# Workflow of pyTorch -> TensorRT

+ A workflow of: rebuild model in TensorRT with exported weights, build TensorRT engine and do inference.

+ Steps to run.

```bash
python3 main.py
```

+ Here is a workflow of:
  + export weights of a trained model from pyTorch to NPZ file.
  + Build TensorRT engine with the weights and do inference

+ Run `00-Data/get-model-part1.py` to generate the weights used by this example.
+ The Python and C++ examples build an FP32 network directly from the exported weights.

```bash
cd C++
make clean && make
./main.exe
```
