# Endpoint-Aware Adaptive Amodal Contour Completion for Occluded Goji Fruit

Reference implementation and evaluation scripts accompanying the manuscript:

> **Endpoint-Aware Adaptive Amodal Contour Completion for Occluded Goji Fruit under Small-Sample Conditions**  
> Mengchuan Cao, Xiaoyuan Wu, Pengxuan Du, and Qingshuang Liu  
> Submitted to *Scientific Reports*.

## Repository Structure

```text
.
├── stereo_goji/                 # Core inference, leaf perception, adaptive gate, and geometry modules
│   ├── draft5_fast_inference.py # End-to-end gate-first automatic pipeline (with C++ acceleration)
│   ├── draft5_endpoint_occlusion_gate.py
│   ├── goji_visible_enclosing_ellipse.py
│   └── fast_bspline_qp.cpp      # C++ Huber B-spline QP & bilinear interpolation solver
├── cpp/
│   └── exact_chord.cpp          # C++ branch-and-bound longest inscribed segment solver
├── experiments/
│   ├── runners/                 # Gate ablation, baseline comparison (incl. AISFormer prep/eval), detector training, robustness & timing runners
│   ├── aisformer/               # AISFormer Colab launcher notebook, runtime notes & anonymized blind-review scoring scripts
│   └── analysis/                # Supporting analysis helpers imported by the runners
├── weights/
│   └── auto_box_detector.pt     # Trained lightweight coordinate-aware box detector (350,373 parameters)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Installation

Python 3.9+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Compile Optional C++ Acceleration (recommended)

**B-spline Huber QP solver** (Apple Silicon macOS):
```bash
clang++ -arch arm64 -O3 -shared -fPIC stereo_goji/fast_bspline_qp.cpp -o stereo_goji/fast_bspline_qp.dylib
```

On Linux:
```bash
g++ -O3 -shared -fPIC stereo_goji/fast_bspline_qp.cpp -o stereo_goji/fast_bspline_qp.so
```

**Exact longest inscribed segment solver**:
```bash
clang++ -O3 -shared -fPIC cpp/exact_chord.cpp -o cpp/exact_chord.dylib   # macOS
# or g++ -O3 -shared -fPIC cpp/exact_chord.cpp -o cpp/exact_chord.so     # Linux
```

## Core Pipeline Overview

1. **Automatic target localization**: predicts a target bounding box on a `256 x 256` target-centered RGB crop using `weights/auto_box_detector.pt` and expands it by a 6-pixel margin.
2. **Training-free endpoint-occlusion gate**: evaluates exterior axial leaf contact (`f_axial >= 0.70`), pole-boundary leaf coverage (`f_boundary >= 0.45`), and visible aspect ratio (`L_vis / W <= 2.35`) directly on the ROI-restricted visible mask.
3. **Adaptive contour completion**:
   - *Pole occluded & ellipse succeeds*: short-circuits directly to minimum-area enclosing-ellipse extrapolation.
   - *Otherwise*: runs the primary enhanced leaf-aware local geometric completion path, with a basic completion fallback if the primary path returns an empty mask.
4. **2D projected-length readout**: computes the exact longest inscribed segment inside the completed mask via branch-and-bound search with strict supercover checking.

## Data Availability

The orchard goji image dataset is **not** included in this repository because public release requires institutional approval. Researchers may request access by emailing the corresponding author (**Mengchuan Cao**, `2018022@nxtc.edu.cn`), subject to institutional permission.

Because the benchmark runner scripts in `experiments/runners/` expect the archived local dataset and baseline checkpoints under `experiments/results/`, they are provided for methodological inspection and reproducibility once dataset access is granted.

## License

This code is released under the [MIT License](LICENSE).
