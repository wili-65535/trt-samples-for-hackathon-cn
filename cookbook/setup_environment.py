#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Install the Cookbook, using the shared pip and Debian download caches."""

import argparse
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import site
import subprocess
import sys
from tempfile import NamedTemporaryFile
import venv
from urllib.parse import urlsplit
from urllib.request import urlretrieve

COOKBOOK = Path(__file__).resolve().parent
SYSTEM_TOOLS = {"graphviz": "dot", "git-lfs": "git-lfs"}
BASE_MODULES = {
    "tensorrt_cookbook": "Cookbook",
    "tensorrt": "TensorRT",
    "torch": "PyTorch",
    "onnx_graphsurgeon": "ONNX GraphSurgeon",
    "onnxruntime": "ONNX Runtime",
    "polygraphy": "Polygraphy",
    "transformers": "Transformers",
    "graphviz": "Graphviz (Python)",
}
DEV_MODULES = {
    "pytest": "pytest",
    "tensorflow": "TensorFlow",
    "tf2onnx": "tf2onnx",
    "jax": "JAX",
    "paddle": "PaddlePaddle",
    "mindspore": "MindSpore",
    "nvidia.dali": "DALI",
    "torch_tensorrt": "Torch-TensorRT",
}
OPTIONAL_MODULES = {"cupy": "CuPy", "oneflow": "OneFlow (legacy workflow)"}

def heading(message):
    print(f"\n== {message}", flush=True)

def download_debs(cache, packages):
    result = subprocess.run(["apt-get", "install", "--print-uris", "-y", "--reinstall", *packages], check=True, capture_output=True, text=True, cwd=cache)
    for line in result.stdout.splitlines():
        if not line.startswith("'"):
            continue
        url, filename, *_ = shlex.split(line)
        if urlsplit(url).scheme not in {"http", "https"} or Path(filename).name != filename or not filename.endswith(".deb"):
            continue
        package = cache / filename
        if not package.is_file():
            partial = package.with_suffix(".deb.part")
            try:
                urlretrieve(url, partial)
                partial.replace(package)
            finally:
                partial.unlink(missing_ok=True)

def install_system_tools(cache):
    missing = [package for package, binary in SYSTEM_TOOLS.items() if shutil.which(binary) is None]
    heading("System tools")
    if not missing:
        print("Graphviz and Git LFS are already available.")
        return
    print("Missing system packages: " + ", ".join(missing), flush=True)
    if not shutil.which("dpkg"):
        print("Install the missing system tools with your platform's package manager.")
        return

    try:
        cache.mkdir(parents=True, exist_ok=True)
        if any(not list(cache.glob(f"{package}_*.deb")) for package in missing):
            download_debs(cache, missing)
        debs = sorted(cache.glob("*.deb"))
        if not debs:
            print("No cached system packages are available.")
            return
        command = ["dpkg", "--install", "--skip-same-version", *(str(path) for path in debs)]
        if os.geteuid() != 0:
            if not shutil.which("sudo"):
                print("Installing the cached system packages requires root or sudo.")
                return
            command.insert(0, "sudo")
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"System package installation did not finish ({error}). Python installation will continue.")

def install_workflow_exporters(requirements_file, cache, env):
    lines = requirements_file.read_text().splitlines()
    exporters = {}
    prefix = "# exporter: "
    for line in lines:
        if line.startswith(prefix):
            framework, requirement = line.removeprefix(prefix).split(maxsplit=1)
            exporters.setdefault(framework, []).append(requirement)

    python_version = f"python-{sys.version_info.major}.{sys.version_info.minor}"
    for framework, requirements in exporters.items():
        directory = cache / "venvs" / python_version / framework
        python = directory / "bin" / "python"
        heading(f"{framework} exporter environment")
        if not python.exists():
            venv.EnvBuilder(system_site_packages=True, with_pip=True).create(directory)
        # A venv inherits the system interpreter, even if this installer runs
        # in another venv. Make that installer's packages visible after the
        # exporter environment's own packages.
        site_packages = subprocess.check_output([str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True, env=env).strip()
        parent_site = Path(site_packages) / "cookbook-parent.pth"
        if sys.prefix == sys.base_prefix:
            parent_site.unlink(missing_ok=True)
        else:
            inherited = "".join(f"import site; site.addsitedir({path!r})\n" for path in site.getsitepackages() if Path(path).is_relative_to(sys.prefix))
            parent_site.write_text(inherited)
        # Carry shared development pins into both exporter environments.
        # The base -r include is kept out of the constraints because its ONNX
        # dependencies are intentionally different from Paddle2ONNX's.
        with NamedTemporaryFile(mode="w", suffix=".txt") as constraints:
            for line in lines:
                line = line.strip()
                if line and not line.startswith(("#", "-")):
                    constraints.write(line + "\n")
            constraints.flush()
            subprocess.run([str(python), "-m", "pip", "install", "-c", constraints.name, *requirements], check=True, env=env)
        print(f"  [OK      ] {', '.join(requirements)}", flush=True)

def report(dev):
    heading("Checking")
    modules = BASE_MODULES | (DEV_MODULES | OPTIONAL_MODULES if dev else {"cupy": OPTIONAL_MODULES["cupy"]})
    for module, label in modules.items():
        try:
            available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            available = False
        status = "OK" if available else "OPTIONAL" if module in OPTIONAL_MODULES else "MISS"
        print(f"  [{status:8}] {label}")
    for package, binary in SYSTEM_TOOLS.items():
        print(f"  [{'OK' if shutil.which(binary) else 'OPTIONAL':8}] {package} ({binary})")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="install development and framework dependencies")
    args = parser.parse_args()

    cache = COOKBOOK / "dependence_packages"
    pip_cache = cache / "pip"
    pip_cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PIP_CACHE_DIR=str(pip_cache))

    install_system_tools(cache / "apt")

    requirements = COOKBOOK / ("requirements-dev.txt" if args.dev else "requirements.txt")
    heading(f"Python dependencies from {requirements.name}")
    pip = [sys.executable, "-m", "pip", "install"]
    subprocess.run([*pip, "-r", str(requirements)], check=True, env=env)
    heading("Editable Cookbook installation")
    subprocess.run([*pip, "--no-build-isolation", "-e", str(COOKBOOK)], check=True, env=env)
    if args.dev:
        install_workflow_exporters(requirements, cache, env)
    report(args.dev)

if __name__ == "__main__":
    main()
