//! PyO3 + NumPy Python bindings for `cfd_kernels_rs`.

use std::path::Path;

use ndarray::{Array1, Array2, Array3, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::math3x3::{from_flat9, to_flat9, Mat3, Vec3};
use crate::openfoam_io::{read_openfoam_internal_field, write_openfoam_symm_tensor_field, OpenFoamField};
use crate::pope_basis::{
    decompose_grad_u, nondimensionalize_grad_p_k, nondimensionalize_sr, pope_invariants,
    pope_tensor_basis, wu2018_invariants, ScalingMode,
};
use crate::realizability::{barycentric_coordinates, project_realizable, symmetric_eigenvalues_3x3};
use crate::tbnn_infer::TbnnModel;

fn parse_scaling(scaling: &str) -> PyResult<ScalingMode> {
    match scaling {
        "ling2016" => Ok(ScalingMode::Ling2016),
        "wu2018" => Ok(ScalingMode::Wu2018),
        other => Err(PyValueError::new_err(format!(
            "Unknown scaling '{other}'. Expected 'ling2016' or 'wu2018'."
        ))),
    }
}

/// Compute Pope (1975) 5 invariants (N, 5) and 10 basis tensors (N, 10, 3, 3) in parallel.
#[pyfunction]
#[pyo3(signature = (grad_u, k, epsilon, scaling="ling2016", openfoam_transpose=false, max_norm=None))]
fn pope_invariants_and_basis<'py>(
    py: Python<'py>,
    grad_u: PyReadonlyArray3<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    epsilon: PyReadonlyArray1<'py, f64>,
    scaling: &str,
    openfoam_transpose: bool,
    max_norm: Option<f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray4<f64>>)> {
    let mode = parse_scaling(scaling)?;
    let gu = grad_u.as_array();
    let k_arr = k.as_array();
    let eps_arr = epsilon.as_array();
    let n = gu.shape()[0];
    if gu.shape() != [n, 3, 3] || k_arr.len() != n || eps_arr.len() != n {
        return Err(PyValueError::new_err(
            "Expected grad_u (N, 3, 3), k (N,), and epsilon (N,).",
        ));
    }

    let gu_vec: Vec<Mat3> = (0..n)
        .map(|i| {
            let mut m = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = gu[[i, r, c]];
                }
            }
            m
        })
        .collect();
    let k_vec: Vec<f64> = k_arr.iter().copied().collect();
    let eps_vec: Vec<f64> = eps_arr.iter().copied().collect();

    let results: Vec<([f64; 5], [Mat3; 10])> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (s, r) = decompose_grad_u(gu_vec[i], openfoam_transpose, true);
            let (sh, rh) = nondimensionalize_sr(s, r, k_vec[i], eps_vec[i], mode, max_norm);
            (pope_invariants(sh, rh), pope_tensor_basis(sh, rh))
        })
        .collect();

    let mut inv_out = Array2::<f64>::zeros((n, 5));
    let mut basis_out = Array4::<f64>::zeros((n, 10, 3, 3));
    for (i, (inv, bas)) in results.into_iter().enumerate() {
        for j in 0..5 {
            inv_out[[i, j]] = inv[j];
        }
        for t in 0..10 {
            for r in 0..3 {
                for c in 0..3 {
                    basis_out[[i, t, r, c]] = bas[t][r][c];
                }
            }
        }
    }

    Ok((inv_out.into_pyarray(py), basis_out.into_pyarray(py)))
}

/// Compute Wu, Xiao & Paterson (2018) 47 invariants (N, 47) in parallel.
#[pyfunction]
#[pyo3(signature = (grad_u, k, epsilon, grad_p, grad_k, u_mean=None, scaling="wu2018", openfoam_transpose=false))]
#[allow(clippy::too_many_arguments)]
fn compute_wu47_invariants<'py>(
    py: Python<'py>,
    grad_u: PyReadonlyArray3<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    epsilon: PyReadonlyArray1<'py, f64>,
    grad_p: PyReadonlyArray2<'py, f64>,
    grad_k: PyReadonlyArray2<'py, f64>,
    u_mean: Option<PyReadonlyArray2<'py, f64>>,
    scaling: &str,
    openfoam_transpose: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mode = parse_scaling(scaling)?;
    let gu = grad_u.as_array();
    let k_arr = k.as_array();
    let eps_arr = epsilon.as_array();
    let gp_arr = grad_p.as_array();
    let gk_arr = grad_k.as_array();
    let n = gu.shape()[0];
    if gu.shape() != [n, 3, 3] || gp_arr.shape() != [n, 3] || gk_arr.shape() != [n, 3] {
        return Err(PyValueError::new_err(
            "Expected grad_u (N,3,3), grad_p (N,3), grad_k (N,3).",
        ));
    }

    let gu_vec: Vec<Mat3> = (0..n)
        .map(|i| {
            let mut m = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = gu[[i, r, c]];
                }
            }
            m
        })
        .collect();
    let k_vec: Vec<f64> = k_arr.iter().copied().collect();
    let eps_vec: Vec<f64> = eps_arr.iter().copied().collect();
    let gp_vec: Vec<Vec3> = (0..n).map(|i| [gp_arr[[i, 0]], gp_arr[[i, 1]], gp_arr[[i, 2]]]).collect();
    let gk_vec: Vec<Vec3> = (0..n).map(|i| [gk_arr[[i, 0]], gk_arr[[i, 1]], gk_arr[[i, 2]]]).collect();
    let um_vec: Option<Vec<Vec3>> = u_mean.map(|a| {
        let av = a.as_array();
        (0..n).map(|i| [av[[i, 0]], av[[i, 1]], av[[i, 2]]]).collect()
    });

    let rows: Vec<[f64; 47]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let g_pope = if openfoam_transpose {
                crate::math3x3::transpose(gu_vec[i])
            } else {
                gu_vec[i]
            };
            let (s, r) = decompose_grad_u(g_pope, false, true);
            let (sh, rh) = nondimensionalize_sr(s, r, k_vec[i], eps_vec[i], mode, None);
            let um = um_vec.as_ref().map(|v| v[i]);
            let (ap, ak) = nondimensionalize_grad_p_k(
                gp_vec[i],
                gk_vec[i],
                k_vec[i],
                eps_vec[i],
                um,
                Some(g_pope),
                1.0,
            );
            wu2018_invariants(sh, rh, ap, ak)
        })
        .collect();

    let mut out = Array2::<f64>::zeros((n, 47));
    for (i, row) in rows.into_iter().enumerate() {
        for j in 0..47 {
            out[[i, j]] = row[j];
        }
    }
    Ok(out.into_pyarray(py))
}

/// Compute Smith (1961) closed-form sorted eigenvalues (N, 3) and barycentric coords (N, 3).
#[pyfunction]
fn smith_eigenvalues_and_barycentric<'py>(
    py: Python<'py>,
    b: PyReadonlyArray3<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let arr = b.as_array();
    let n = arr.shape()[0];
    if arr.shape() != [n, 3, 3] {
        return Err(PyValueError::new_err("Expected anisotropy tensor shape (N, 3, 3)."));
    }
    let mut eigs = Array2::<f64>::zeros((n, 3));
    let mut bary = Array2::<f64>::zeros((n, 3));
    for i in 0..n {
        let mut m = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] = arr[[i, r, c]];
            }
        }
        let e = symmetric_eigenvalues_3x3(m);
        let c = barycentric_coordinates(m);
        for k in 0..3 {
            eigs[[i, k]] = e[k];
            bary[[i, k]] = c[k];
        }
    }
    Ok((eigs.into_pyarray(py), bary.into_pyarray(py)))
}

/// Project anisotropy tensors (N, 3, 3) into the Lumley realizable triangle in parallel.
#[pyfunction]
fn project_realizable_batch<'py>(
    py: Python<'py>,
    b: PyReadonlyArray3<'py, f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let arr = b.as_array();
    let n = arr.shape()[0];
    if arr.shape() != [n, 3, 3] {
        return Err(PyValueError::new_err("Expected shape (N, 3, 3)."));
    }
    let mats: Vec<Mat3> = (0..n)
        .map(|i| {
            let mut m = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = arr[[i, r, c]];
                }
            }
            m
        })
        .collect();
    let projected: Vec<Mat3> = mats.into_par_iter().map(project_realizable).collect();

    let mut out = Array3::<f64>::zeros((n, 3, 3));
    for (i, m) in projected.into_iter().enumerate() {
        for r in 0..3 {
            for c in 0..3 {
                out[[i, r, c]] = m[r][c];
            }
        }
    }
    Ok(out.into_pyarray(py))
}

/// Read an OpenFOAM ASCII internalField into a NumPy array.
#[pyfunction]
#[pyo3(signature = (path, n_cells_if_uniform=None, transpose_tensor=false))]
fn read_openfoam_field<'py>(
    py: Python<'py>,
    path: &str,
    n_cells_if_uniform: Option<usize>,
    transpose_tensor: bool,
) -> PyResult<PyObject> {
    let field = read_openfoam_internal_field(Path::new(path), n_cells_if_uniform, transpose_tensor)
        .map_err(PyValueError::new_err)?;
    match field {
        OpenFoamField::Scalar(v) => Ok(Array1::from_vec(v).into_pyarray(py).into_any().unbind()),
        OpenFoamField::Vector(v) => {
            let n = v.len();
            let mut out = Array2::<f64>::zeros((n, 3));
            for (i, row) in v.into_iter().enumerate() {
                out[[i, 0]] = row[0];
                out[[i, 1]] = row[1];
                out[[i, 2]] = row[2];
            }
            Ok(out.into_pyarray(py).into_any().unbind())
        }
        OpenFoamField::SymmTensor(v) | OpenFoamField::Tensor(v) => {
            let n = v.len();
            let mut out = Array3::<f64>::zeros((n, 3, 3));
            for (i, flat) in v.into_iter().enumerate() {
                let m = from_flat9(&flat);
                for r in 0..3 {
                    for c in 0..3 {
                        out[[i, r, c]] = m[r][c];
                    }
                }
            }
            Ok(out.into_pyarray(py).into_any().unbind())
        }
    }
}

/// Write a symmetric (N, 3, 3) tensor field as OpenFOAM ASCII `volSymmTensorField`.
#[pyfunction]
#[pyo3(signature = (path, tensor, object_name="b_tbnn", dimensions="[0 0 0 0 0 0 0]", location="0"))]
fn write_openfoam_symm_tensor(
    path: &str,
    tensor: PyReadonlyArray3<'_, f64>,
    object_name: &str,
    dimensions: &str,
    location: &str,
) -> PyResult<()> {
    let arr = tensor.as_array();
    let n = arr.shape()[0];
    if arr.shape() != [n, 3, 3] {
        return Err(PyValueError::new_err("Expected tensor shape (N, 3, 3)."));
    }
    let flat: Vec<[f64; 9]> = (0..n)
        .map(|i| {
            let mut m = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = arr[[i, r, c]];
                }
            }
            to_flat9(m)
        })
        .collect();
    write_openfoam_symm_tensor_field(Path::new(path), &flat, object_name, dimensions, location)
        .map_err(PyValueError::new_err)
}

#[pyclass(name = "TbnnModel")]
struct PyTbnnModel {
    inner: TbnnModel,
}

#[pymethods]
impl PyTbnnModel {
    #[staticmethod]
    fn from_json(path: &str) -> PyResult<Self> {
        let inner = TbnnModel::from_json_file(Path::new(path)).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (grad_u, k, epsilon, grad_p=None, grad_k=None, u_mean=None, enforce_realizability=true))]
    #[allow(clippy::too_many_arguments)]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        grad_u: PyReadonlyArray3<'py, f64>,
        k: PyReadonlyArray1<'py, f64>,
        epsilon: PyReadonlyArray1<'py, f64>,
        grad_p: Option<PyReadonlyArray2<'py, f64>>,
        grad_k: Option<PyReadonlyArray2<'py, f64>>,
        u_mean: Option<PyReadonlyArray2<'py, f64>>,
        enforce_realizability: bool,
    ) -> PyResult<(
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let gu = grad_u.as_array();
        let n = gu.shape()[0];
        let gu_vec: Vec<Mat3> = (0..n)
            .map(|i| {
                let mut m = [[0.0; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        m[r][c] = gu[[i, r, c]];
                    }
                }
                m
            })
            .collect();
        let k_vec: Vec<f64> = k.as_array().iter().copied().collect();
        let eps_vec: Vec<f64> = epsilon.as_array().iter().copied().collect();
        let gp_vec: Option<Vec<Vec3>> = grad_p.map(|a| {
            let av = a.as_array();
            (0..n).map(|i| [av[[i, 0]], av[[i, 1]], av[[i, 2]]]).collect()
        });
        let gk_vec: Option<Vec<Vec3>> = grad_k.map(|a| {
            let av = a.as_array();
            (0..n).map(|i| [av[[i, 0]], av[[i, 1]], av[[i, 2]]]).collect()
        });
        let um_vec: Option<Vec<Vec3>> = u_mean.map(|a| {
            let av = a.as_array();
            (0..n).map(|i| [av[[i, 0]], av[[i, 1]], av[[i, 2]]]).collect()
        });

        let preds = self.inner.predict_batch(
            &gu_vec,
            &k_vec,
            &eps_vec,
            gp_vec.as_deref(),
            gk_vec.as_deref(),
            um_vec.as_deref(),
            enforce_realizability,
        );

        let mut bt = Array3::<f64>::zeros((n, 3, 3));
        let mut bl = Array3::<f64>::zeros((n, 3, 3));
        let mut bn = Array3::<f64>::zeros((n, 3, 3));
        let mut g1 = Array1::<f64>::zeros(n);
        for (i, p) in preds.into_iter().enumerate() {
            g1[i] = p.g1;
            for r in 0..3 {
                for c in 0..3 {
                    bt[[i, r, c]] = p.b_total[r][c];
                    bl[[i, r, c]] = p.b_linear[r][c];
                    bn[[i, r, c]] = p.b_nonlinear[r][c];
                }
            }
        }
        Ok((
            bt.into_pyarray(py),
            bl.into_pyarray(py),
            bn.into_pyarray(py),
            g1.into_pyarray(py),
        ))
    }

    /// ABI v1.1 prediction returning `(b_total, b_linear, b_nonlinear, nut_eff, sigma_epi, sigma_alea)`.
    #[pyo3(signature = (grad_u, k, epsilon, grad_p=None, grad_k=None, u_mean=None, enforce_realizability=true))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn predict_with_uq<'py>(
        &self,
        py: Python<'py>,
        grad_u: PyReadonlyArray3<'py, f64>,
        k: PyReadonlyArray1<'py, f64>,
        epsilon: PyReadonlyArray1<'py, f64>,
        grad_p: Option<PyReadonlyArray2<'py, f64>>,
        grad_k: Option<PyReadonlyArray2<'py, f64>>,
        u_mean: Option<PyReadonlyArray2<'py, f64>>,
        enforce_realizability: bool,
    ) -> PyResult<(
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let gu = grad_u.as_array();
        let n = gu.shape()[0];
        let gu_vec: Vec<Mat3> = (0..n)
            .map(|i| {
                let mut m = [[0.0; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        m[r][c] = gu[[i, r, c]];
                    }
                }
                m
            })
            .collect();
        let k_vec: Vec<f64> = k.as_array().iter().copied().collect();
        let eps_vec: Vec<f64> = epsilon.as_array().iter().copied().collect();
        let gp_vec: Option<Vec<Vec3>> = grad_p.map(|a| {
            let av = a.as_array();
            (0..n).map(|i| [av[[i, 0]], av[[i, 1]], av[[i, 2]]]).collect()
        });
        let gk_vec: Option<Vec<Vec3>> = grad_k.map(|a| {
            let av = a.as_array();
            (0..n).map(|i| [av[[i, 0]], av[[i, 1]], av[[i, 2]]]).collect()
        });
        let um_vec: Option<Vec<Vec3>> = u_mean.map(|a| {
            let av = a.as_array();
            (0..n).map(|i| [av[[i, 0]], av[[i, 1]], av[[i, 2]]]).collect()
        });

        let preds = self.inner.predict_batch(
            &gu_vec,
            &k_vec,
            &eps_vec,
            gp_vec.as_deref(),
            gk_vec.as_deref(),
            um_vec.as_deref(),
            enforce_realizability,
        );

        let mut bt = Array3::<f64>::zeros((n, 3, 3));
        let mut bl = Array3::<f64>::zeros((n, 3, 3));
        let mut bn = Array3::<f64>::zeros((n, 3, 3));
        let mut nut = Array1::<f64>::zeros(n);
        let mut sepi = Array1::<f64>::zeros(n);
        let mut salea = Array1::<f64>::zeros(n);
        for (i, p) in preds.into_iter().enumerate() {
            nut[i] = p.nut_eff;
            sepi[i] = p.sigma_epi;
            salea[i] = p.sigma_alea;
            for r in 0..3 {
                for c in 0..3 {
                    bt[[i, r, c]] = p.b_total[r][c];
                    bl[[i, r, c]] = p.b_linear[r][c];
                    bn[[i, r, c]] = p.b_nonlinear[r][c];
                }
            }
        }
        Ok((
            bt.into_pyarray(py),
            bl.into_pyarray(py),
            bn.into_pyarray(py),
            nut.into_pyarray(py),
            sepi.into_pyarray(py),
            salea.into_pyarray(py),
        ))
    }
}

#[pymodule]
fn cfd_kernels_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pope_invariants_and_basis, m)?)?;
    m.add_function(wrap_pyfunction!(compute_wu47_invariants, m)?)?;
    m.add_function(wrap_pyfunction!(smith_eigenvalues_and_barycentric, m)?)?;
    m.add_function(wrap_pyfunction!(project_realizable_batch, m)?)?;
    m.add_function(wrap_pyfunction!(read_openfoam_field, m)?)?;
    m.add_function(wrap_pyfunction!(write_openfoam_symm_tensor, m)?)?;
    m.add_class::<PyTbnnModel>()?;
    Ok(())
}
