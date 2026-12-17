# Engine Printer

+ Print input / output information of a TensorRT engine, from the plan file alone.

+ Steps to run.

```bash
python3 main.py
python3 main.py model.plan
```

`main.py` builds the MNIST example when called without a path. Pass a plan path to
print its tensor I/O and profile shapes. A plan that cannot be loaded produces a
diagnostic and exit status 1.

For a trusted version-compatible plan with an embedded lean runtime, use
`python3 main.py --allow-host-code model.plan`.
