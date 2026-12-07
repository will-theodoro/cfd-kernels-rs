# CFD Kernels RS (`cfd-kernels-rs`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**High-performance Rust (`PyO3`/`maturin` + C-ABI) numerical kernels for OpenFOAM field I/O, Pope (1975) / Wu (2018) tensor algebra, and zero-LibTorch TBNN inference.**

---

## Ecosystem Role

Part of the modular 3-repository CFD + SciML ecosystem built around [`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs):

1. **[`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs)** — PyTorch GPU training, mathematical V&V, UQ ensembles, and model export.
2. **`cfd-kernels-rs` (this repo)** — Pre-compiled cross-platform Python wheels (Windows, Linux, macOS via `maturin`) accelerating CPU-bound bottlenecks + optional C-ABI static library (`cbindgen`) for OpenFOAM C++.
3. **[`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)** — OpenFOAM C++ `RASModel` and `tbnnFoam` coupled 3D RANS solvers.

---

## Planned High-ROI Modules

| Module | Target Bottleneck | Integration |
| :--- | :--- | :--- |
| `openfoam_io` | Parallel (`rayon`) ASCII & binary OpenFOAM field parser/writer (10×–50× faster than pure Python regex) | Drop-in accelerator for `cfd-torch-labs/src/io/openfoam.py` |
| `turbulence_cpu` | `float64` Pope 5 / Wu 47 invariants, 10 basis tensors, Smith (1961) closed-form 3×3 eigenvalues, Lumley projection & `tbnn_weights.json` (ABI v1.0) forward pass | Python (`PyO3`) + C-ABI (`.a`/`.so`) for `cfd-openfoam-tbnn` |
| `duct_rans_cpu` | Fast CPU iterative/FVM secondary-flow solvers for fine 2D/3D meshes | Optional backend for *a posteriori* validation |

### Numerical Verification Contract
Every Rust kernel will be CI-verified against PyTorch `float64` reference outputs from `cfd-torch-labs` to `< 1e-12` tolerance across Windows, Linux, and macOS wheels.

---

## Roadmap

- [ ] Initialize Cargo workspace + `PyO3` / `maturin` packaging + multi-OS wheel CI (`windows-latest`, `ubuntu-latest`, `macos-latest`)
- [ ] Implement parallel OpenFOAM ASCII/binary parser (`openfoam_io`)
- [ ] Implement `float64` Pope/Wu tensor algebra + JSON ABI v1.0 TBNN inference (`turbulence_cpu`) + `cbindgen` C headers
- [ ] Publish pre-compiled wheel & wire optional `[native]` extra in `cfd-torch-labs`

---

## Git Workflow
`feature/*` / `fix/*` → PR → `develop` → PR → `main`.

Released under the [MIT License](LICENSE).
