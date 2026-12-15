# 06-Workflow

+ Common workflow of using TensorRT from DL frameworks.
+ TensorRT integration in PyTorch, TensorFlow, PaddlePaddle, ONNX Runtime and DALI.

+ Install and test the enabled workflows from the cookbook root.

  ```bash
  python3 setup_environment.py --dev
  python3 tests/run_tests.py --include '06-Workflow/**' --all-frameworks
  ```

+ The development setup installs TensorFlow CPU, JAX, Flax, Optax, PaddlePaddle CPU, MindSpore and CUDA 13 DALI. TensorRT still executes inference on the GPU.
+ JAX2ONNX and Paddle2ONNX use their own interpreters under `dependence_packages/venvs/`. All requirements, including the per-exporter entries consumed by the setup script, are listed in `requirements-dev.txt`. The base environment uses `onnxruntime-gpu` for both CPU and GPU execution providers. JAX2ONNX declares the separate `onnxruntime` distribution and Paddle2ONNX requires ONNX at most 1.17. The corresponding `main.py` selects its interpreter automatically after development setup.
+ Torch-TensorRT uses the compatible build supplied by the recommended NGC image. The OneFlow requirement is recorded separately in the development manifest because the stable PyPI wheels do not support Python 3.12. The native TF-TRT, Paddle Inference TensorRT and ONNX Runtime TensorRT EP examples retain their explicit skip markers for their separate runtime compatibility requirements.

## DALI-TensorRT

+ Minimal runnable example of integrating NVIDIA DALI preprocessing with TensorRT inference.

## Workflow of JAX -> ONNX -> TensorRT

+ A workflow of: train model in JAX, export model to ONNX through `jax2onnx`, parse ONNX in TensorRT, build TensorRT engine and do inference.

## Workflow of Mindspore -> ONNX -> TensorRT

+ A workflow of: train model in Mindspore, export model to ONNX, parse ONNX in TensorRT, build TensorRT engine and do inference.

## Model Optimizer

+ FP8 and INT8 post-training quantization with ModelOpt, compiled by the Torch-TensorRT Dynamo frontend.

## ONNXRuntime-TensorRT

+ Use ONNX Runtime TensorRT Execution Provider (EP) for inference, and compare latency with CUDA EP.

## Workflow of OneFlow -> ONNX -> TensorRT

+ A workflow of: train model in OneFlow, export model to ONNX, parse ONNX in TensorRT, build TensorRT engine and do inference.

## Paddle-TensorRT

+ Use Paddle Inference embedded TensorRT for inference, and compare latency with Paddle GPU predictor.

## Workflow of Paddlepaddle -> ONNX -> TensorRT

+ A workflow of: export trained model from Paddlepaddle to ONNX, parse ONNX in TensorRT, build TensorRT engine and do inference.

## PyTorch-KVCache-ONNX-TensorRT

+ An **autoregressive** model end to end: PyTorch → ONNX → TensorRT, with a KV cache.

## Workflow of ModelOptimizer post-processing -> TensorRT

+ A workflow of: train a model in pyTorch, post-process it into a reduced-precision model with **NVIDIA TensorRT Model Optimizer (ModelOptimizer)**, then parse the resulting ONNX in TensorRT, build a **strongly-typed** engine and do inference.

## Workflow of pyTorch -> ONNX -> TensorRT

+ A workflow of: export trained model from pyTorch to ONNX, parse ONNX in TensorRT, build TensorRT engine and do inference.

## Workflow of pyTorch -> TensorRT

+ A workflow of: rebuild model in TensorRT with exported weights, build TensorRT engine and do inference.

## Semantic Segmentation (C++ runtime)

+ A vision runtime in C++: read an image, run the engine, write a class map — with the pre- and post-processing that the tensor-in/tensor-out examples leave out.

## TensorFlow-TensorRT

+ Train a TF2 CNN model on MNIST data from `00-Data`, then compare inference latency between:

## Workflow of TensorFlow2 -> ONNX -> TensorRT

+ A workflow of: export trained model from TensorFlow2 to ONNX, parse ONNX in TensorRT, build TensorRT engine and do inference.

## Torch-TensorRT

The examples have moved to [20-PyTorch/Torch-TensorRT](../../20-PyTorch/Torch-TensorRT/README.md).
