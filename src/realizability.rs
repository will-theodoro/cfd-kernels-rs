//! Smith (1961) closed-form 3x3 symmetric eigenvalues, Lumley realizability & Banerjee barycentric map.

use std::f64::consts::PI;

use crate::math3x3::{det3, deviatoric, frobenius_norm, scale, sub, symmetrize, trace, Mat3, EYE3};

const SQRT3_OVER_2: f64 = 0.866_025_403_784_438_6;

/// Closed-form trigonometric eigenvalues (lambda_1 >= lambda_2 >= lambda_3) of a symmetric 3x3 matrix.
///
/// Reference: O. K. Smith, "Eigenvalues of a symmetric 3 x 3 matrix", Commun. ACM 4(4), 168 (1961).
pub fn symmetric_eigenvalues_3x3(mat: Mat3) -> [f64; 3] {
    let a = symmetrize(mat);
    let q = trace(a) / 3.0;
    let a_minus_qi = sub(a, scale(EYE3, q));
    let p_sq = {
        let fn2 = frobenius_norm(a_minus_qi);
        (fn2 * fn2) / 6.0
    };
    let p = p_sq.sqrt();

    if p <= 1.0e-15 {
        return [q, q, q];
    }

    let b = scale(a_minus_qi, 1.0 / p);
    let r = (0.5 * det3(b)).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;

    let lam1 = q + 2.0 * p * phi.cos();
    let lam3 = q + 2.0 * p * (phi + (2.0 * PI / 3.0)).cos();
    let lam2 = 3.0 * q - lam1 - lam3;

    let mut eigs = [lam1, lam2, lam3];
    eigs.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    eigs
}

/// Check physical realizability of anisotropy tensor b_ij: -1/3 - tol <= lambda_alpha <= 2/3 + tol.
pub fn is_realizable(b: Mat3, tol: f64) -> bool {
    let eigs = symmetric_eigenvalues_3x3(b);
    eigs[2] >= (-1.0 / 3.0 - tol) && eigs[0] <= (2.0 / 3.0 + tol)
}

/// Isotropically contract unrealizable anisotropy tensors into the Lumley realizable triangle.
pub fn project_realizable(b: Mat3) -> Mat3 {
    let b_dev = deviatoric(symmetrize(b));
    let eigs = symmetric_eigenvalues_3x3(b_dev);
    let lam_max = eigs[0];
    let lam_min = eigs[2];

    let eps = 1.0e-12;
    let alpha_low = if lam_min < -1.0 / 3.0 {
        (1.0 / 3.0) / (-lam_min).max(eps)
    } else {
        1.0
    };
    let alpha_high = if lam_max > 2.0 / 3.0 {
        (2.0 / 3.0) / lam_max.max(eps)
    } else {
        1.0
    };
    let alpha = alpha_low.min(alpha_high).clamp(0.0, 1.0);
    scale(b_dev, alpha)
}

/// Banerjee et al. (2007) barycentric coordinates (C_1c, C_2c, C_3c).
pub fn barycentric_coordinates(b: Mat3) -> [f64; 3] {
    let [lam1, lam2, lam3] = symmetric_eigenvalues_3x3(b);
    [lam1 - lam2, 2.0 * (lam2 - lam3), 3.0 * lam3 + 1.0]
}

/// Map anisotropy tensor b_ij to 2D equilateral barycentric triangle coordinates (x_B, y_B).
pub fn barycentric_xy(b: Mat3) -> [f64; 2] {
    let [c1c, _c2c, c3c] = barycentric_coordinates(b);
    [c1c + 0.5 * c3c, SQRT3_OVER_2 * c3c]
}
