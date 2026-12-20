//! High-performance Rust kernels for CFD: OpenFOAM ASCII I/O, Pope (1975) / Wu (2018)
//! tensor integrity bases, Smith (1961) 3x3 eigenvalues, Lumley realizability, and
//! native TBNN ABI v1.0 inference (PyO3 + C-ABI).

pub mod ffi;
pub mod math3x3;
pub mod openfoam_io;
pub mod pope_basis;
pub mod realizability;
pub mod tbnn_infer;

#[cfg(feature = "python")]
mod python_bindings;

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_3;

    use crate::math3x3::{
        frobenius_norm, matvec, mul, skew_from_vec, sub, to_flat9, trace, transpose, Mat3, Vec3,
    };
    use crate::openfoam_io::{
        read_openfoam_internal_field, write_openfoam_symm_tensor_field, OpenFoamField,
    };
    use crate::pope_basis::{decompose_grad_u, pope_invariants, pope_tensor_basis, wu2018_invariants};
    use crate::realizability::{
        barycentric_coordinates, barycentric_xy, is_realizable, project_realizable,
        symmetric_eigenvalues_3x3,
    };
    use crate::tbnn_infer::TbnnModel;

    fn rotation_matrix(alpha: f64, beta: f64, gamma: f64) -> Mat3 {
        let (sa, ca) = alpha.sin_cos();
        let (sb, cb) = beta.sin_cos();
        let (sg, cg) = gamma.sin_cos();
        let rx = [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
        let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
        let rz = [[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]];
        mul(rz, mul(ry, rx))
    }

    fn max_abs_diff(a: Mat3, b: Mat3) -> f64 {
        let d = sub(a, b);
        d.iter()
            .flat_map(|r| r.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn test_pope_basis_symmetry_tracelessness_and_so3_equivariance() {
        let grad_u: Mat3 = [[0.4, -1.3, 0.8], [0.9, -0.1, -0.6], [-0.5, 1.1, -0.3]];
        let (s, r) = decompose_grad_u(grad_u, false, true);
        let q = rotation_matrix(0.7, -1.1, 0.45);
        let qt = transpose(q);

        // Verify Q is proper orthogonal: Q^T Q = I
        let s_rot = mul(q, mul(s, qt));
        let r_rot = mul(q, mul(r, qt));

        let inv = pope_invariants(s, r);
        let inv_rot = pope_invariants(s_rot, r_rot);
        assert!(inv[0] >= 0.0);
        assert!(inv[1] <= 0.0);
        for i in 0..5 {
            assert!(
                (inv[i] - inv_rot[i]).abs() < 1.0e-12,
                "Pope invariant {i} violated SO(3): {} vs {}",
                inv[i],
                inv_rot[i]
            );
        }

        let basis = pope_tensor_basis(s, r);
        let basis_rot = pope_tensor_basis(s_rot, r_rot);
        for n in 0..10 {
            let sym_err = max_abs_diff(basis[n], transpose(basis[n]));
            let tr_err = trace(basis[n]).abs();
            assert!(sym_err < 1.0e-13, "T^({}) asymmetry: {sym_err}", n + 1);
            assert!(tr_err < 1.0e-13, "T^({}) trace: {tr_err}", n + 1);

            let expected = mul(q, mul(basis[n], qt));
            let eq_err = max_abs_diff(basis_rot[n], expected);
            assert!(
                eq_err < 1.0e-12,
                "T^({}) SO(3) equivariance error: {eq_err}",
                n + 1
            );
        }
    }

    #[test]
    fn test_wu2018_47_invariants_so3_invariance_and_pope_consistency() {
        let grad_u: Mat3 = [[0.7, 1.2, -0.4], [-0.8, 0.2, 0.9], [0.6, -1.1, -0.9]];
        let (s, r) = decompose_grad_u(grad_u, false, true);
        let gp: Vec3 = [0.35, -0.72, 0.51];
        let gk: Vec3 = [-0.61, 0.29, 0.44];
        let ap = skew_from_vec(gp);
        let ak = skew_from_vec(gk);

        let inv47 = wu2018_invariants(s, r, ap, ak);
        let inv5 = pope_invariants(s, r);
        assert!((inv47[0] - inv5[0]).abs() < 1.0e-13);
        assert!((inv47[2] - inv5[1]).abs() < 1.0e-13);
        assert!((inv47[1] - inv5[2]).abs() < 1.0e-13);
        assert!((inv47[9] - inv5[3]).abs() < 1.0e-13);
        assert!((inv47[12] - inv5[4]).abs() < 1.0e-13);

        let q = rotation_matrix(-0.5, 1.23, 0.88);
        let qt = transpose(q);
        let s_rot = mul(q, mul(s, qt));
        let r_rot = mul(q, mul(r, qt));
        let ap_rot = skew_from_vec(matvec(q, gp));
        let ak_rot = skew_from_vec(matvec(q, gk));

        let inv47_rot = wu2018_invariants(s_rot, r_rot, ap_rot, ak_rot);
        for i in 0..47 {
            let err = (inv47[i] - inv47_rot[i]).abs();
            let tol = 1.0e-11 * (1.0 + inv47[i].abs());
            assert!(
                err < tol,
                "Wu2018 invariant {i} SO(3) error: {err} (val={})",
                inv47[i]
            );
        }
    }

    #[test]
    fn test_smith_eigenvalues_lumley_vertices_and_projection() {
        // Isotropic degenerate case p = 0
        let b_3c: Mat3 = [[0.0; 3]; 3];
        assert_eq!(symmetric_eigenvalues_3x3(b_3c), [0.0, 0.0, 0.0]);
        let c3 = barycentric_coordinates(b_3c);
        assert!((c3[0]).abs() < 1.0e-12 && (c3[1]).abs() < 1.0e-12 && (c3[2] - 1.0).abs() < 1.0e-12);
        let xy3 = barycentric_xy(b_3c);
        assert!((xy3[0] - 0.5).abs() < 1.0e-12 && (xy3[1] - FRAC_PI_3.sin()).abs() < 1.0e-12);

        // 1-component vertex
        let b_1c: Mat3 = [
            [2.0 / 3.0, 0.0, 0.0],
            [0.0, -1.0 / 3.0, 0.0],
            [0.0, 0.0, -1.0 / 3.0],
        ];
        let c1 = barycentric_coordinates(b_1c);
        assert!((c1[0] - 1.0).abs() < 1.0e-12 && c1[1].abs() < 1.0e-12 && c1[2].abs() < 1.0e-12);

        // 2-component vertex
        let b_2c: Mat3 = [
            [1.0 / 6.0, 0.0, 0.0],
            [0.0, 1.0 / 6.0, 0.0],
            [0.0, 0.0, -1.0 / 3.0],
        ];
        let c2 = barycentric_coordinates(b_2c);
        assert!(c2[0].abs() < 1.0e-12 && (c2[1] - 1.0).abs() < 1.0e-12 && c2[2].abs() < 1.0e-12);

        // Unrealizable tensor projected cleanly inside Lumley triangle
        let b_bad: Mat3 = [[1.2, 0.1, 0.0], [0.1, -0.4, 0.0], [0.0, 0.0, -0.8]];
        assert!(!is_realizable(b_bad, 1.0e-6));
        let b_ok = project_realizable(b_bad);
        assert!(is_realizable(b_ok, 1.0e-9));
        assert!(trace(b_ok).abs() < 1.0e-12);
    }

    #[test]
    fn test_openfoam_ascii_io_roundtrip() {
        let tmp = std::env::temp_dir().join("cfd_kernels_rs_test_b_tbnn");
        let b0: Mat3 = [[0.2, 0.05, -0.02], [0.05, -0.1, 0.03], [-0.02, 0.03, -0.1]];
        let b1: Mat3 = [[-0.08, 0.01, 0.04], [0.01, 0.12, -0.01], [0.04, -0.01, -0.04]];
        let flat = [to_flat9(b0), to_flat9(b1)];

        write_openfoam_symm_tensor_field(&tmp, &flat, "b_tbnn", "[0 0 0 0 0 0 0]", "1000").unwrap();
        let parsed = read_openfoam_internal_field(&tmp, None, false).unwrap();
        let _ = std::fs::remove_file(&tmp);

        match parsed {
            OpenFoamField::SymmTensor(vals) => {
                assert_eq!(vals.len(), 2);
                for k in 0..9 {
                    assert!((vals[0][k] - flat[0][k]).abs() < 1.0e-6);
                    assert!((vals[1][k] - flat[1][k]).abs() < 1.0e-6);
                }
            }
            _ => panic!("Expected SymmTensor variant"),
        }
    }

    #[test]
    fn test_tbnn_json_abi_boussinesq_and_so3_equivariance() {
        let json = r#"{
            "schema_version": "1.0",
            "model_name": "boussinesq",
            "invariant_set": "pope5",
            "n_invariants": 5,
            "n_basis": 10,
            "scaling": "ling2016",
            "invariant_norm": "rational",
            "max_norm": 10.0,
            "standardize": false,
            "expect_openfoam_grad": false,
            "c_mu": 0.09,
            "feature_stats": { "mean": [0,0,0,0,0], "std": [1,1,1,1,1] },
            "state_dict": {}
        }"#;

        let model = TbnnModel::from_json_str(json).unwrap();
        let grad_u: Mat3 = [[0.2, 0.9, -0.3], [-0.4, -0.1, 0.5], [0.2, -0.7, -0.1]];
        let pred = model.predict_cell(grad_u, 0.05, 0.05, None, None, None, false);
        let (s, _) = decompose_grad_u(grad_u, false, true);
        assert!(frobenius_norm(sub(pred.b_total, crate::math3x3::scale(s, -0.09))) < 1.0e-12);
        assert!((pred.nut_eff - 0.09 * 0.05).abs() < 1.0e-12);

        // SO(3) rotation check
        let q = rotation_matrix(0.4, -0.9, 1.1);
        let qt = transpose(q);
        let pred_rot =
            model.predict_cell(mul(q, mul(grad_u, qt)), 0.05, 0.05, None, None, None, false);
        assert!(max_abs_diff(pred_rot.b_total, mul(q, mul(pred.b_total, qt))) < 1.0e-12);
    }

    #[test]
    fn test_pytorch_float64_wu47_ensemble_uq_parity() {
        let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("pytorch_parity_fixture.json");
        let raw = std::fs::read_to_string(&fixture_path)
            .expect("Missing tests/pytorch_parity_fixture.json");
        let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let model_json = serde_json::to_string(&parsed["model"]).unwrap();
        let model = TbnnModel::from_json_str(&model_json).unwrap();

        let ref_obj = &parsed["ref"];
        let gu: Mat3 = serde_json::from_value(ref_obj["grad_u"].clone()).unwrap();
        let k: f64 = ref_obj["k"].as_f64().unwrap();
        let eps: f64 = ref_obj["eps"].as_f64().unwrap();
        let gp: [f64; 3] = serde_json::from_value(ref_obj["grad_p"].clone()).unwrap();
        let gk: [f64; 3] = serde_json::from_value(ref_obj["grad_k"].clone()).unwrap();
        let um: [f64; 3] = serde_json::from_value(ref_obj["u_mean"].clone()).unwrap();
        let b_ref: Mat3 = serde_json::from_value(ref_obj["b_total"].clone()).unwrap();
        let g1_ref: f64 = ref_obj["g1"].as_f64().unwrap();
        let nut_ref: f64 = ref_obj["nut_eff"].as_f64().unwrap();
        let epi_ref: f64 = ref_obj["sigma_epi"].as_f64().unwrap();
        let alea_ref: f64 = ref_obj["sigma_alea"].as_f64().unwrap();

        let pred = model.predict_cell(gu, k, eps, Some(gp), Some(gk), Some(um), true);
        assert!(
            max_abs_diff(pred.b_total, b_ref) < 1.0e-11,
            "b_total PyTorch parity mismatch: max_diff={}",
            max_abs_diff(pred.b_total, b_ref)
        );
        assert!((pred.g1 - g1_ref).abs() < 1.0e-11, "g1 mismatch: {} vs {}", pred.g1, g1_ref);
        assert!(
            (pred.nut_eff - nut_ref).abs() < 1.0e-11,
            "nut_eff (wu2018) mismatch: {} vs {}",
            pred.nut_eff,
            nut_ref
        );
        assert!(
            (pred.sigma_epi - epi_ref).abs() < 1.0e-11,
            "sigma_epi mismatch: {} vs {}",
            pred.sigma_epi,
            epi_ref
        );
        assert!(
            (pred.sigma_alea - alea_ref).abs() < 1.0e-11,
            "sigma_alea mismatch: {} vs {}",
            pred.sigma_alea,
            alea_ref
        );
    }

    #[test]
    fn test_degenerate_std_sanitization_masks_to_unity() {
        let json = r#"{
            "schema_version": "1.1",
            "model_name": "boussinesq",
            "invariant_set": "pope5",
            "n_invariants": 5,
            "n_basis": 10,
            "scaling": "ling2016",
            "invariant_norm": "rational",
            "max_norm": 10.0,
            "standardize": true,
            "expect_openfoam_grad": false,
            "c_mu": 0.09,
            "feature_stats": { "mean": [0, 0, 0, 0, 0], "std": [0.5, 1e-12, 0.0, 1e-6, 2.0] },
            "state_dict": {}
        }"#;
        let model = TbnnModel::from_json_str(json).unwrap();
        assert_eq!(model.std, vec![0.5, 1.0, 1.0, 1.0, 2.0]);
    }

    #[test]
    fn test_ling_tbnn_default_leaky_relu_and_stress_conservation_when_g1_positive() {
        // 1-layer LingTBNN with negative input to verify LeakyReLU(0.01) vs Tanh
        // and positive g1 > 0 to verify stress-conserving b_linear = 0, b_nonlinear = b_total.
        let json = r#"{
            "schema_version": "1.1",
            "model_name": "ling_tbnn",
            "invariant_set": "pope5",
            "n_invariants": 5,
            "n_basis": 10,
            "scaling": "ling2016",
            "invariant_norm": "none",
            "max_norm": null,
            "standardize": false,
            "expect_openfoam_grad": false,
            "c_mu": 0.09,
            "feature_stats": { "mean": [0,0,0,0,0], "std": [1,1,1,1,1] },
            "state_dict": {
                "backbone.0.weight": [[-1.0, 0.0, 0.0, 0.0, 0.0]],
                "backbone.0.bias": [-1.0],
                "head.weight": [[1.0],[0.0],[0.0],[0.0],[0.0],[0.0],[0.0],[0.0],[0.0],[0.0]],
                "head.bias": [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }
        }"#;
        let model = TbnnModel::from_json_str(json).unwrap();
        // With inv = [1.0, ...], pre-act = -2.0 -> LeakyReLU(0.01) = -0.02 -> g1 = 0.25 - 0.02 = 0.23 > 0
        let g = model.predict_coefficients(&[1.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((g[0] - 0.23).abs() < 1.0e-14, "Expected LeakyReLU g1=0.23, got {}", g[0]);

        let grad_u: Mat3 = [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let pred = model.predict_cell(grad_u, 1.0, 1.0, None, None, None, false);
        assert!(pred.g1 > 0.0);
        assert_eq!(pred.nut_eff, 0.0);
        assert_eq!(pred.b_linear, [[0.0; 3]; 3]);
        assert!(max_abs_diff(pred.b_nonlinear, pred.b_total) < 1.0e-15);
    }
}
