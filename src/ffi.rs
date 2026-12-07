//! C-ABI (`extern "C"`) bindings enabling zero-LibTorch integration from OpenFOAM C++.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;
use std::slice;

use crate::math3x3::{from_flat9, to_flat9, Mat3, Vec3};
use crate::realizability::project_realizable;
use crate::tbnn_infer::TbnnModel;

/// Opaque handle owned by C/C++ callers.
pub struct CfdTbnnHandle {
    model: TbnnModel,
}

/// Load a `tbnn_weights.json` (ABI v1.0) model from disk. Returns NULL on error.
///
/// # Safety
/// `json_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn cfd_tbnn_load(json_path: *const c_char) -> *mut CfdTbnnHandle {
    if json_path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path_str) = CStr::from_ptr(json_path).to_str() else {
        return std::ptr::null_mut();
    };
    match TbnnModel::from_json_file(Path::new(path_str)) {
        Ok(model) => Box::into_raw(Box::new(CfdTbnnHandle { model })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Free a model handle previously allocated by `cfd_tbnn_load`.
///
/// # Safety
/// `handle` must be NULL or a pointer returned by `cfd_tbnn_load` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn cfd_tbnn_free(handle: *mut CfdTbnnHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Run parallel batch TBNN inference over `n_cells`.
///
/// Layouts:
///   - `grad_u_in`: `n_cells * 9` row-major f64
///   - `k_in`, `eps_in`: `n_cells` f64
///   - `grad_p_in`, `grad_k_in`: optional (`NULL` allowed for Pope 5-invariant models), `n_cells * 3`
///   - `b_total_out`, `b_linear_out`, `b_nonlinear_out`: `n_cells * 9` row-major f64
///   - `g1_out`: optional (`NULL` allowed), `n_cells` f64
///
/// Returns 0 on success, non-zero on invalid arguments.
///
/// # Safety
/// All non-null pointers must point to valid memory of the documented lengths.
#[no_mangle]
pub unsafe extern "C" fn cfd_tbnn_predict_batch(
    handle: *const CfdTbnnHandle,
    n_cells: usize,
    grad_u_in: *const f64,
    k_in: *const f64,
    eps_in: *const f64,
    grad_p_in: *const f64,
    grad_k_in: *const f64,
    enforce_realizability: bool,
    b_total_out: *mut f64,
    b_linear_out: *mut f64,
    b_nonlinear_out: *mut f64,
    g1_out: *mut f64,
) -> i32 {
    if handle.is_null()
        || grad_u_in.is_null()
        || k_in.is_null()
        || eps_in.is_null()
        || b_total_out.is_null()
        || b_linear_out.is_null()
        || b_nonlinear_out.is_null()
    {
        return -1;
    }

    let model = &(*handle).model;
    let gu_slice = slice::from_raw_parts(grad_u_in, n_cells * 9);
    let k_slice = slice::from_raw_parts(k_in, n_cells);
    let eps_slice = slice::from_raw_parts(eps_in, n_cells);

    let grad_u: Vec<Mat3> = gu_slice.chunks_exact(9).map(from_flat9).collect();
    let grad_p: Option<Vec<Vec3>> = if grad_p_in.is_null() {
        None
    } else {
        let s = slice::from_raw_parts(grad_p_in, n_cells * 3);
        Some(s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
    };
    let grad_k: Option<Vec<Vec3>> = if grad_k_in.is_null() {
        None
    } else {
        let s = slice::from_raw_parts(grad_k_in, n_cells * 3);
        Some(s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
    };

    let preds = model.predict_batch(
        &grad_u,
        k_slice,
        eps_slice,
        grad_p.as_deref(),
        grad_k.as_deref(),
        enforce_realizability,
    );

    let bt = slice::from_raw_parts_mut(b_total_out, n_cells * 9);
    let bl = slice::from_raw_parts_mut(b_linear_out, n_cells * 9);
    let bn = slice::from_raw_parts_mut(b_nonlinear_out, n_cells * 9);
    let g1 = if g1_out.is_null() {
        None
    } else {
        Some(slice::from_raw_parts_mut(g1_out, n_cells))
    };

    for (i, pred) in preds.iter().enumerate() {
        let off = i * 9;
        bt[off..off + 9].copy_from_slice(&to_flat9(pred.b_total));
        bl[off..off + 9].copy_from_slice(&to_flat9(pred.b_linear));
        bn[off..off + 9].copy_from_slice(&to_flat9(pred.b_nonlinear));
    }
    if let Some(g1_buf) = g1 {
        for (i, pred) in preds.iter().enumerate() {
            g1_buf[i] = pred.g1;
        }
    }
    0
}

/// Project `n_cells` anisotropy tensors (flat 3x3 row-major) into the Lumley realizable triangle.
///
/// # Safety
/// `b_in` and `b_out` must point to valid buffers of length `n_cells * 9`.
#[no_mangle]
pub unsafe extern "C" fn cfd_project_realizable_batch(
    n_cells: usize,
    b_in: *const f64,
    b_out: *mut f64,
) -> i32 {
    if b_in.is_null() || b_out.is_null() {
        return -1;
    }
    let inp = slice::from_raw_parts(b_in, n_cells * 9);
    let out = slice::from_raw_parts_mut(b_out, n_cells * 9);
    for i in 0..n_cells {
        let off = i * 9;
        let proj = project_realizable(from_flat9(&inp[off..off + 9]));
        out[off..off + 9].copy_from_slice(&to_flat9(proj));
    }
    0
}
