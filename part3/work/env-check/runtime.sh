#!/usr/bin/env bash
# Source this file from the environment's project directory.
export PART3_ROOT="$PWD"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export MAX_JOBS="${MAX_JOBS:-4}"
export UV_CACHE_DIR="$PART3_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PART3_ROOT/cache/python"
export TORCH_EXTENSIONS_DIR="$PART3_ROOT/cache/torch-extensions"
export HF_HOME="$PART3_ROOT/cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export XDG_CACHE_HOME="$PART3_ROOT/cache/xdg"
export TMPDIR="$PART3_ROOT/tmp"
export PATH="$PART3_ROOT/env/bin:$PART3_ROOT/bin:$CUDA_HOME/bin:$PATH"
