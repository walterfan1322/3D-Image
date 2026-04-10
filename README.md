# 3D-Image

A toolkit for converting 2D images and microscopy image stacks into 3D volumetric data and mesh models.

## Features

### Microscopy Stack Processing (`3dimage/`)
- Convert stacked 2D TIFF slices into 3D volumetric data
- FFT-based phase correlation alignment with subpixel refinement
- Running-reference drift reduction for long image sequences
- Maximum Intensity Projection (MIP) in three orthographic directions (XY, XZ, YZ)
- Alignment shift export to CSV for quality analysis

### Image-to-3D Mesh Generation (`3dmodel/`)
- Single-image to 3D mesh conversion using OpenAI's **Shap-E** model
- Multi-view mesh generation with latent merging
- Automatic background removal (rembg + GrabCut fallback)
- 360° turntable GIF preview and six-view orthographic rendering
- OBJ + MTL textured mesh output
- Open3D point cloud filtering and alpha-shape mesh reconstruction
- Integrated **InstantMesh** for fast image-to-3D reconstruction (base/large configs)

## Project Structure

```
3D-Image/
├── 3dimage/
│   ├── stack_to_3d.py                    # Basic TIFF stack → 3D volume
│   ├── stack_to_3D_with_correlation.py   # Advanced alignment + MIP
│   └── test_shift.py                     # Alignment validation utility
├── 3dmodel/
│   ├── img2mesh.py                       # Single-image → 3D mesh (Shap-E)
│   ├── img2mesh2.py                      # Multi-view → 3D mesh
│   ├── downloadshape.py                  # Pre-download model weights
│   ├── test.py                           # Testing script
│   ├── requirements.txt
│   ├── shap_e_model_cache/               # Shap-E config files
│   └── InstantMesh-img-to-3D/            # InstantMesh integration
│       ├── app.py                        # Gradio web UI
│       ├── configs/                      # Model configurations
│       └── src/                          # Core model code
└── .gitignore
```

## Installation

```bash
# 3dmodel dependencies
cd 3dmodel
pip install -r requirements.txt

# InstantMesh dependencies (optional)
cd InstantMesh-img-to-3D
pip install -r requirements.txt
```

## Usage

### Stack TIFF Slices to 3D Volume

```bash
# Basic stacking
python 3dimage/stack_to_3d.py --input-dir ./slices --output output_stack.tif

# With alignment and MIP generation
python 3dimage/stack_to_3D_with_correlation.py \
    --input-dir ./slices \
    --output output_stack.tif \
    --align --subpixel --running-ref --save-shifts --save-mips
```

### Single Image to 3D Mesh

```bash
python 3dmodel/img2mesh.py --img photo.jpg --cuda
```

### Multi-View 3D Mesh

```bash
python 3dmodel/img2mesh2.py --views view1.jpg view2.jpg view3.jpg --cuda
```

## Input / Output Formats

| Type | Input | Output |
|------|-------|--------|
| Microscopy | TIFF slices | Multi-page TIFF (Z×H×W), MIP PNG, shift CSV |
| Image-to-3D | JPG / PNG | OBJ + MTL mesh, 360° GIF, 6-view PNG |

## Tech Stack

- **PyTorch** — Deep learning framework
- **Shap-E** — OpenAI 3D generative model
- **InstantMesh** — Fast image-to-3D (DINO-ViT + Triplane + FlexiCubes)
- **OpenCV / Pillow / tifffile** — Image processing
- **Open3D / trimesh** — 3D geometry processing
- **rembg** — Background removal

## Note

Model weights (`.pt` files, ~4.6 GB) are not included. They will be downloaded automatically on first run, or you can pre-download them:

```bash
python 3dmodel/downloadshape.py
```
