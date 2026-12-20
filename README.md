# CFD Kernels RS (`cfd-kernels-rs`)

[![CI](https://github.com/will-theodoro/cfd-kernels-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/will-theodoro/cfd-kernels-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**High-performance Rust (`PyO3`/`maturin` + C-ABI) numerical kernels for parallel OpenFOAM ASCII field I/O, Pope (1975) / Wu (2018) `float64` tensor algebra, Smith (1961) 3×3 eigenvalues, Lumley realizability, and zero-LibTorch TBNN ABI v1.1 inference with UQ.**

---

## Implemented Modules

| Module | File | Capabilities |
| :--- | :--- | :--- |
| **3×3 Tensor Algebra** | `src/math3x3.rs` | Stack-allocated `f64` matrix/vector algebra (`Mat3`, `Vec3`, deviatoric, skew dual) |
| **Pope (1975) & Wu (2018)** | `src/pope_basis.rs` | 5 Pope invariants, 10 $SO(3)$-equivariant basis tensors, 47 Wu invariants ($\{S, R, A_p, A_k\}$ with `u_mean`), `ling2016` & `wu2018` scaling |
| **Realizability & Smith (1961)** | `src/realizability.rs` | Closed-form trigonometric 3×3 symmetric eigenvalues, Lumley isotropic projection, Banerjee barycentric coordinates |
| **Parallel OpenFOAM I/O** | `src/openfoam_io.rs` | `rayon`-parallel ASCII `internalField` parser/writer (`scalar`, `vector`, `tensor`, `symmTensor`) with `fvc::grad(U)` transpose |
| **Native TBNN Inference** | `src/tbnn_infer.rs` | Zero-alloc Rayon `tbnn_weights.json` (ABI v1.1) evaluator from [`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs) (`boussinesq`, `ling_tbnn`, `residual_tbnn`, `heteroscedastic_tbnn`, `ensemble_tbnn`), stress-conserving $g_1 \ge 0$ split, degenerate `std <= 1e-6` sanitization, and epistemic/aleatoric UQ |
| **C-ABI Static Library** | `src/ffi.rs` + `include/cfd_kernels.h` | `extern "C"` exports (`libcfd_kernels_rs.a`, C-ABI v1 & v2 UQ) for direct linking inside [`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn) |
| **Python Bindings** | `src/python_bindings.rs` | `PyO3` + `NumPy` wheels built via `maturin` (Linux `ubuntu-latest` CI & automated GitHub Releases) |

---

## Verified `float64` Parity & Throughput (`v0.2.0`)

Across all 4 exported `protocol-v1.1` closures (`periodic_hills_ling_pope5`, `periodic_hills_ling_wu47`, `square_duct_ensemble_wu47`, `periodic_hills_ensemble_wu47`), 3-way numerical parity (`PyTorch float64 ↔ C++17 ↔ Rust C-ABI`) holds within **`< 3.1 × 10⁻¹⁵`** max absolute error on $b_{ij}$ (`6.68e-16` to `3.05e-15`), `<= 7.15e-16` on epistemic $\sigma_{\text{epi}}$, and `<= 1.37e-15` on aleatoric $\sigma_{\text{alea}}$.

Measured inference wall-time per RANS iteration on real 3D OpenFOAM meshes (WSL2, 20 logical CPUs, `-O3`, Rayon zero-alloc `ScratchBuf` vs C++17 OpenMP):

| Model (ABI v1.1) | Mesh Cells | C++17 (1 thread) | C++17 OpenMP (20 threads) | **Rust C-ABI Rayon (20 threads)** | Speedup vs C++ 20t |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `LingTBNN (Pope-5)` | 14,751 | 26.63 ms | 15.71 ms | **8.50 ms** | **1.85×** |
| `DeepEnsembleTBNN (Wu-47, M=5)` | 9,216 | 454.11 ms | 120.79 ms | **72.13 ms** | **1.67×** |
| `DeepEnsembleTBNN (Wu-47, M=5)` | 14,751 | 732.95 ms | 140.46 ms | **115.80 ms** | **1.21×** |

---

## Usage

### Rust Tests & C Static Library
```bash
cargo test --verbose
cargo build --release
gcc -O2 -Iinclude tests/c_abi_smoke.c target/release/libcfd_kernels_rs.a -lpthread -ldl -lm -o c_abi_smoke
./c_abi_smoke
```

### Python Wheel (`maturin` or Prebuilt GitHub Release)
```bash
# Install prebuilt wheel from GitHub Releases (no Rust toolchain required):
# Download the matching .whl from https://github.com/will-theodoro/cfd-kernels-rs/releases
pip install cfd_kernels_rs-*.whl

# Or build locally from source:
maturin develop --release
python -c "import numpy as np, cfd_kernels_rs as ck; print(dir(ck))"
```

### Automated Releases (`v*` Tags)
Pushing a semantic version tag (e.g., `git tag v0.2.0 && git push origin v0.2.0`) triggers [`.github/workflows/release.yml`](.github/workflows/release.yml), which automatically verifies `cargo test` + `clippy`, builds Linux (`ubuntu-latest`) Python 3.11/3.12 wheels + `cfd-kernels-rs-c-abi-linux-x86_64.tar.gz` (`lib/libcfd_kernels_rs.a` + `include/cfd_kernels.h`), generates `SHA256SUMS.txt`, and publishes a GitHub Release.

---

## Ecosystem
- **[`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs)** — PyTorch training, mathematical V&V, UQ ensembles, SpaRTA symbolic closures & `tbnn_weights.json` export.
- **[`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)** — OpenFOAM ESI (v2406–v2606+) & Foundation 11 C++ `tbnnFoam`, `tbnnNonlinearKE`, and `tbnnNonlinearSST` `RASModels` (with native SpaRTA & $R_k$ coupling).

Released under the [MIT License](LICENSE).
