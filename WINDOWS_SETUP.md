# TRELLIS Windows Setup Guide

This fork contains patches to run Microsoft TRELLIS on Windows with CUDA 12.x and modern xformers.

## Prerequisites

- Windows 10/11
- NVIDIA GPU with CUDA support (tested on RTX 4090)
- CUDA Toolkit 12.x or 13.x installed
- Visual Studio 2019-2022 Build Tools (with C++ workload)
- Miniconda or Anaconda

## Installation

### 1. Clone this repository

```bash
git clone --recursive https://github.com/YOUR_USERNAME/TRELLIS.git
cd TRELLIS
```

### 2. Create conda environment

```bash
conda create -n trellis python=3.10 -y
conda activate trellis
```

### 3. Install PyTorch with CUDA

```bash
pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install basic dependencies

```bash
pip install pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy ninja rembg onnxruntime trimesh open3d xatlas pyvista pymeshfix igraph transformers huggingface_hub
pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
```

### 5. Install xformers

```bash
pip install xformers==0.0.28.post2 --index-url https://download.pytorch.org/whl/cu124
```

### 6. Install spconv

```bash
pip install spconv-cu120
```

### 7. Install kaolin

```bash
pip install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
```

### 8. Build CUDA extensions

Set environment variables (adjust CUDA path if needed):

```bash
export CUDA_HOME="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1"
export TORCH_CUDA_ARCH_LIST="8.9"  # Adjust for your GPU (8.9 for RTX 4090)
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"
```

Build nvdiffrast:
```bash
git clone https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast
pip install /tmp/nvdiffrast
```

Build diffoctreerast:
```bash
git clone --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git /tmp/diffoctreerast
pip install /tmp/diffoctreerast
```

Build mip-splatting:
```bash
git clone https://github.com/autonomousvision/mip-splatting.git /tmp/mip-splatting
pip install /tmp/mip-splatting/submodules/diff-gaussian-rasterization/
```

### 9. Install Gradio for demo

```bash
pip install gradio==4.44.1 gradio_litmodel3d==0.0.1
```

### 10. Patch gradio_client (required for gradio 4.44.1)

Edit `site-packages/gradio_client/utils.py` and add these fixes:

In `get_type()` function, add at the beginning:
```python
if not isinstance(schema, dict):
    return "any"
```

In `_json_schema_to_python_type()` function, add at the beginning:
```python
if isinstance(schema, bool):
    return "Any"
```

## Running the Demo

```bash
cd TRELLIS
export ATTN_BACKEND=xformers
export SPCONV_ALGO=native
python app.py
```

Then open http://127.0.0.1:7860 in your browser.

## Patches Applied in This Fork

1. **xformers API fix**: Updated `BlockDiagonalMask` import path from `xops.fmha.BlockDiagonalMask` to `xops.fmha.attn_bias.BlockDiagonalMask` for compatibility with xformers 0.0.28+

2. **DINOv2 offline support**: Modified pipeline to use locally cached DINOv2 model to avoid GitHub API rate limits and 503 errors

## GPU Architecture Reference

| GPU | TORCH_CUDA_ARCH_LIST |
|-----|---------------------|
| RTX 4090, 4080, 4070 | 8.9 |
| RTX 3090, 3080, 3070 | 8.6 |
| RTX 2080, 2070 | 7.5 |
| A100 | 8.0 |

## Troubleshooting

### "Triton not available" warning
This is normal on Windows. Triton doesn't support Windows, but xformers will work without it.

### CUDA version mismatch
If you get CUDA version errors, you may need to patch PyTorch's `cpp_extension.py`:
```python
# Find and comment out the RuntimeError for CUDA mismatch
```

### Visual Studio version not supported
Add `-allow-unsupported-compiler` to NVCC flags as shown above.
