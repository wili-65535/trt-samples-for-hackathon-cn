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
