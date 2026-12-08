# CFD Kernels RS (`cfd-kernels-rs`)

[![CI](https://github.com/will-theodoro/cfd-kernels-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/will-theodoro/cfd-kernels-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**High-performance Rust (`PyO3`/`maturin` + C-ABI) numerical kernels for parallel OpenFOAM ASCII field I/O, Pope (1975) / Wu (2018) `float64` tensor algebra, Smith (1961) 3×3 eigenvalues, Lumley realizability, and zero-LibTorch TBNN ABI v1.0 inference.**

---

## Implemented Modules

| Module | File | Capabilities |
| :--- | :--- | :--- |
| **3×3 Tensor Algebra** | `src/math3x3.rs` | Stack-allocated `f64` matrix/vector algebra (`Mat3`, `Vec3`, deviatoric, skew dual) |
| **Pope (1975) & Wu (2018)** | `src/pope_basis.rs` | 5 Pope invariants, 10 $SO(3)$-equivariant basis tensors, 47 Wu invariants ($\{S, R, A_p, A_k\}$), `ling2016` & `wu2018` scaling |
| **Realizability & Smith (1961)** | `src/realizability.rs` | Closed-form trigonometric 3×3 symmetric eigenvalues, Lumley isotropic projection, Banerjee barycentric coordinates |
| **Parallel OpenFOAM I/O** | `src/openfoam_io.rs` | `rayon`-parallel ASCII `internalField` parser/writer (`scalar`, `vector`, `tensor`, `symmTensor`) with `fvc::grad(U)` transpose |
| **Native TBNN Inference** | `src/tbnn_infer.rs` | Loads `tbnn_weights.json` (ABI v1.0) from [`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs) (`boussinesq`, `ling_tbnn`, `residual_tbnn`, `heteroscedastic_tbnn`, `ensemble_tbnn`) |
| **C-ABI Static Library** | `src/ffi.rs` + `include/cfd_kernels.h` | `extern "C"` exports (`libcfd_kernels_rs.a`) for direct linking inside [`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn) |
| **Python Bindings** | `src/python_bindings.rs` | `PyO3` + `NumPy` wheels built via `maturin` on Windows, Linux, and macOS |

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
Pushing a semantic version tag (e.g., `git tag v0.1.0 && git push origin v0.1.0`) triggers [`.github/workflows/release.yml`](.github/workflows/release.yml), which automatically verifies `cargo test` + `clippy`, builds Python 3.11/3.12 wheels (Linux, Windows, macOS) + `cfd-kernels-rs-c-abi-linux-x86_64.tar.gz` (`lib/libcfd_kernels_rs.a` + `include/cfd_kernels.h`), generates `SHA256SUMS.txt`, and publishes a GitHub Release.

---

## Ecosystem
- **[`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs)** — PyTorch training, mathematical V&V, UQ ensembles & `tbnn_weights.json` export.
- **[`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)** — OpenFOAM-11 C++ `tbnnFoam` and coupled `tbnnNonlinearKE` `RASModel`.

Released under the [MIT License](LICENSE).
