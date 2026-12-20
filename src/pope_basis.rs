//! Pope (1975) 5 invariants & 10 basis tensors + Wu, Xiao & Paterson (2018) 47 invariants.

use crate::math3x3::{
    add, deviatoric, frobenius_norm, matvec, mul, scale, skew_from_vec, sub, trace, transpose,
    vec3_norm, Mat3, Vec3, EYE3,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalingMode {
    Ling2016,
    Wu2018,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvariantNorm {
    Rational,
    SignedLog,
    None,
}

/// Decompose Pope/Ling velocity gradient grad_u[i][j] = dU_i/dx_j into (S, R).
pub fn decompose_grad_u(grad_u: Mat3, openfoam_transpose: bool, enforce_traceless_s: bool) -> (Mat3, Mat3) {
    let g = if openfoam_transpose {
        transpose(grad_u)
    } else {
        grad_u
    };
    let gt = transpose(g);
    let mut s = scale(add(g, gt), 0.5);
    let r = scale(sub(g, gt), 0.5);
    if enforce_traceless_s {
        s = deviatoric(s);
    }
    (s, r)
}

/// Nondimensionalize (S, R) using Ling (2016) k/eps or Wu (2018) norm-bounded scaling.
pub fn nondimensionalize_sr(
    s: Mat3,
    r: Mat3,
    k: f64,
    epsilon: f64,
    mode: ScalingMode,
    max_norm: Option<f64>,
) -> (Mat3, Mat3) {
    let eps_floor = 1.0e-12;
    let k_safe = k.max(eps_floor);
    let eps_safe = epsilon.max(eps_floor);

    match mode {
        ScalingMode::Ling2016 => {
            let tau = k_safe / eps_safe;
            let mut s_hat = scale(s, tau);
            let mut r_hat = scale(r, tau);
            if let Some(cap) = max_norm {
                let sn = frobenius_norm(s_hat).max(eps_floor);
                let rn = frobenius_norm(r_hat).max(eps_floor);
                if sn > cap {
                    s_hat = scale(s_hat, cap / sn);
                }
                if rn > cap {
                    r_hat = scale(r_hat, cap / rn);
                }
            }
            (s_hat, r_hat)
        }
        ScalingMode::Wu2018 => {
            let inv_tau = eps_safe / k_safe;
            let s_hat = scale(s, 1.0 / (frobenius_norm(s) + inv_tau));
            let r_hat = scale(r, 1.0 / (frobenius_norm(r) + inv_tau));
            (s_hat, r_hat)
        }
    }
}

/// Build bounded antisymmetric pressure and TKE gradient tensors (A_p, A_k) per Wu et al. (2018).
pub fn nondimensionalize_grad_p_k(
    grad_p: Vec3,
    grad_k: Vec3,
    k: f64,
    epsilon: f64,
    u_mean: Option<Vec3>,
    grad_u: Option<Mat3>,
    rho: f64,
) -> (Mat3, Mat3) {
    let eps_floor = 1.0e-12;
    let k_safe = k.max(eps_floor);
    let eps_safe = epsilon.max(eps_floor);
    let turb_accel = eps_safe / k_safe.sqrt();

    let gk_denom = (vec3_norm(grad_k) + turb_accel).max(eps_floor);
    let gk_hat = [grad_k[0] / gk_denom, grad_k[1] / gk_denom, grad_k[2] / gk_denom];

    let p_scale = match (u_mean, grad_u) {
        (Some(u), Some(gu)) => {
            let conv = matvec(gu, u);
            (rho * vec3_norm(conv)).max(1.0e-6 * rho * turb_accel)
        }
        _ => rho * turb_accel,
    };
    let gp_denom = (vec3_norm(grad_p) + p_scale).max(eps_floor);
    let gp_hat = [grad_p[0] / gp_denom, grad_p[1] / gp_denom, grad_p[2] / gp_denom];

    (skew_from_vec(gp_hat), skew_from_vec(gk_hat))
}

/// Pope (1975) 5 independent scalar invariants of (S_hat, R_hat).
pub fn pope_invariants(s: Mat3, r: Mat3) -> [f64; 5] {
    let s2 = mul(s, s);
    let r2 = mul(r, r);
    let s3 = mul(s2, s);
    [
        trace(s2),
        trace(r2),
        trace(s3),
        trace(mul(r2, s)),
        trace(mul(r2, s2)),
    ]
}

/// Pope (1975) 10 symmetric, trace-free SO(3)-equivariant integrity-basis tensors.
pub fn pope_tensor_basis(s: Mat3, r: Mat3) -> [Mat3; 10] {
    let s2 = mul(s, s);
    let r2 = mul(r, r);
    let sr = mul(s, r);
    let rs = mul(r, s);
    let rs2 = mul(r, s2);
    let s2r = mul(s2, r);
    let r2s = mul(r2, s);
    let sr2 = mul(s, r2);
    let r2s2 = mul(r2, s2);
    let s2r2 = mul(s2, r2);

    let t1 = deviatoric(s);
    let t2 = sub(sr, rs);
    let t3 = deviatoric(s2);
    let t4 = deviatoric(r2);
    let t5 = sub(rs2, s2r);
    let t6 = sub(add(r2s, sr2), scale(EYE3, (2.0 / 3.0) * trace(sr2)));
    let t7 = sub(mul(r, sr2), mul(r2s, r));
    let t8 = sub(mul(s, rs2), mul(s2r, s));
    let t9 = sub(add(r2s2, s2r2), scale(EYE3, (2.0 / 3.0) * trace(s2r2)));
    let t10 = sub(mul(r, s2r2), mul(r2s2, r));

    [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10]
}

/// Wu, Xiao & Paterson (2018) 47 minimal-integrity-basis invariants of {S, R, A_p, A_k}.
pub fn wu2018_invariants(s: Mat3, r: Mat3, ap: Mat3, ak: Mat3) -> [f64; 47] {
    let s2 = mul(s, s);
    let s3 = mul(s2, s);
    let r2 = mul(r, r);
    let ap2 = mul(ap, ap);
    let ak2 = mul(ak, ak);

    let rap = mul(r, ap);
    let rak = mul(r, ak);
    let apak = mul(ap, ak);
    let r2s = mul(r2, s);
    let ap2s = mul(ap2, s);
    let ak2s = mul(ak2, s);

    [
        // Pure S (2)
        trace(s2),
        trace(s3),
        // Pure antisymmetric (7)
        trace(r2),
        trace(ap2),
        trace(ak2),
        trace(rap),
        trace(rak),
        trace(apak),
        trace(mul(rap, ak)),
        // S + 1 antisymmetric (9)
        trace(r2s),
        trace(ap2s),
        trace(ak2s),
        trace(mul(r2, s2)),
        trace(mul(ap2, s2)),
        trace(mul(ak2, s2)),
        trace(mul(mul(r2s, r), s2)),
        trace(mul(mul(ap2s, ap), s2)),
        trace(mul(mul(ak2s, ak), s2)),
        // S + 2 antisymmetric (24)
        trace(mul(rap, s)),
        trace(mul(rak, s)),
        trace(mul(apak, s)),
        trace(mul(rap, s2)),
        trace(mul(rak, s2)),
        trace(mul(apak, s2)),
        trace(mul(mul(r2, ap), s)),
        trace(mul(mul(ap2, r), s)),
        trace(mul(mul(r2, ak), s)),
        trace(mul(mul(ak2, r), s)),
        trace(mul(mul(ap2, ak), s)),
        trace(mul(mul(ak2, ap), s)),
        trace(mul(mul(r2, ap), s2)),
        trace(mul(mul(ap2, r), s2)),
        trace(mul(mul(r2, ak), s2)),
        trace(mul(mul(ak2, r), s2)),
        trace(mul(mul(ap2, ak), s2)),
        trace(mul(mul(ak2, ap), s2)),
        trace(mul(mul(r2s, ap), s2)),
        trace(mul(mul(ap2s, r), s2)),
        trace(mul(mul(r2s, ak), s2)),
        trace(mul(mul(ak2s, r), s2)),
        trace(mul(mul(ap2s, ak), s2)),
        trace(mul(mul(ak2s, ap), s2)),
        // S + 3 antisymmetric (5)
        trace(mul(mul(rap, ak), s)),
        trace(mul(mul(rak, ap), s)),
        trace(mul(mul(rap, ak), s2)),
        trace(mul(mul(rak, ap), s2)),
        trace(mul(mul(mul(rap, s), ak), s2)),
    ]
}

#[inline]
pub fn normalize_invariant_scalar(val: f64, mode: InvariantNorm) -> f64 {
    match mode {
        InvariantNorm::Rational => val / (1.0 + val.abs()),
        InvariantNorm::SignedLog => {
            if val > 0.0 {
                val.ln_1p()
            } else if val < 0.0 {
                -(-val).ln_1p()
            } else {
                0.0
            }
        }
        InvariantNorm::None => val,
    }
}
