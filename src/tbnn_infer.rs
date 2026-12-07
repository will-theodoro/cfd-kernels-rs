//! Native Rust TBNN inference engine loading `tbnn_weights.json` (ABI v1.0 / v1.1) from `cfd-torch-labs`.
//!
//! Supports `boussinesq`, `ling_tbnn`, `residual_tbnn`, `heteroscedastic_tbnn`, and
//! `ensemble_tbnn` with zero LibTorch / Python runtime dependency, including:
//!   - Wu, Xiao & Paterson (2018) `u_mean` convective pressure scaling
//!   - Scaling-consistent effective eddy viscosity `nut_eff` (`ling2016` vs `wu2018`)
//!   - Epistemic (Bessel-corrected 1/(M-1)) & heteroscedastic aleatoric uncertainty (`sigma_epi`, `sigma_alea`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use rayon::prelude::*;
use serde::Deserialize;
use serde_json::Value;

use crate::math3x3::{add, frobenius_norm, scale, sub, transpose, Mat3, Vec3, ZERO3};
use crate::pope_basis::{
    decompose_grad_u, nondimensionalize_grad_p_k, nondimensionalize_sr, normalize_invariant_scalar,
    pope_invariants, pope_tensor_basis, wu2018_invariants, InvariantNorm, ScalingMode,
};
use crate::realizability::project_realizable;

#[derive(Debug, Deserialize)]
struct FeatureStatsJson {
    mean: Vec<f64>,
    std: Vec<f64>,
}

fn default_min_log_var() -> f64 {
    -13.0
}

fn default_max_log_var() -> f64 {
    0.0
}

#[derive(Debug, Deserialize)]
struct TbnnAbiJson {
    schema_version: String,
    model_name: String,
    invariant_set: String,
    n_invariants: usize,
    n_basis: usize,
    scaling: String,
    invariant_norm: String,
    max_norm: Option<f64>,
    standardize: bool,
    expect_openfoam_grad: bool,
    c_mu: f64,
    #[serde(default = "default_min_log_var")]
    min_log_var: f64,
    #[serde(default = "default_max_log_var")]
    max_log_var: f64,
    feature_stats: FeatureStatsJson,
    state_dict: HashMap<String, Value>,
}

#[derive(Debug, Clone)]
struct DenseLayer {
    weight: Vec<Vec<f64>>, // (out_dim, in_dim)
    bias: Vec<f64>,        // (out_dim)
}

impl DenseLayer {
    fn forward(&self, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.bias.len());
        for (row, &b) in self.weight.iter().zip(self.bias.iter()) {
            let mut acc = b;
            for (&w, &xi) in row.iter().zip(x.iter()) {
                acc += w * xi;
            }
            out.push(acc);
        }
        out
    }
}

#[derive(Debug, Clone)]
struct LayerNorm1d {
    weight: Vec<f64>,
    bias: Vec<f64>,
}

impl LayerNorm1d {
    fn forward(&self, x: &[f64]) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let inv_std = 1.0 / (var + 1.0e-5).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, &v)| ((v - mean) * inv_std) * self.weight[i] + self.bias[i])
            .collect()
    }
}

#[derive(Debug, Clone)]
struct ResidualBlock {
    norm: LayerNorm1d,
    fc1: DenseLayer,
    fc2: DenseLayer,
}

#[inline]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn apply_act(x: f64, use_silu: bool) -> f64 {
    if use_silu {
        silu(x)
    } else {
        x.tanh()
    }
}

#[derive(Debug, Clone)]
struct ResidualMember {
    input_proj: DenseLayer,
    blocks: Vec<ResidualBlock>,
    final_norm: LayerNorm1d,
    head: DenseLayer,
    log_var_head: Option<DenseLayer>,
    anchor: Vec<f64>,
    use_silu: bool,
}

impl ResidualMember {
    fn forward_encoded(&self, x: &[f64]) -> Vec<f64> {
        let mut h = self.input_proj.forward(x);
        for blk in &self.blocks {
            let normed = blk.norm.forward(&h);
            let mut z = blk.fc1.forward(&normed);
            for v in &mut z {
                *v = apply_act(*v, self.use_silu);
            }
            let delta = blk.fc2.forward(&z);
            for (hi, di) in h.iter_mut().zip(delta.iter()) {
                *hi += *di;
            }
        }
        self.final_norm.forward(&h)
    }

    fn predict_coeffs_and_log_var(
        &self,
        x: &[f64],
        min_log_var: f64,
        max_log_var: f64,
    ) -> (Vec<f64>, Option<f64>) {
        let h_norm = self.forward_encoded(x);
        let mut g = self.head.forward(&h_norm);
        for (gi, ai) in g.iter_mut().zip(self.anchor.iter()) {
            *gi += *ai;
        }
        let log_var = self.log_var_head.as_ref().map(|lvh| {
            let raw = lvh.forward(&h_norm)[0];
            min_log_var + (max_log_var - min_log_var) * sigmoid(raw)
        });
        (g, log_var)
    }
}

#[derive(Debug, Clone)]
enum ModelWeights {
    Boussinesq { c_mu: f64, n_basis: usize },
    LingMlp { hidden: Vec<DenseLayer>, head: DenseLayer },
    Residual { members: Vec<ResidualMember> },
}

#[derive(Debug, Clone)]
pub struct TbnnPrediction {
    pub b_total: Mat3,
    pub b_linear: Mat3,
    pub b_nonlinear: Mat3,
    pub g1: f64,
    pub nut_eff: f64,
    pub sigma_epi: f64,
    pub sigma_alea: f64,
}

#[derive(Debug, Clone)]
pub struct TbnnModel {
    pub model_name: String,
    pub is_wu47: bool,
    pub n_invariants: usize,
    pub n_basis: usize,
    pub scaling: ScalingMode,
    pub inv_norm: InvariantNorm,
    pub max_norm: Option<f64>,
    pub standardize: bool,
    pub expect_openfoam_grad: bool,
    pub min_log_var: f64,
    pub max_log_var: f64,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    weights: ModelWeights,
}

fn parse_vec1d(sd: &HashMap<String, Value>, key: &str) -> Result<Vec<f64>, String> {
    let val = sd
        .get(key)
        .ok_or_else(|| format!("Missing state_dict key '{key}'"))?;
    serde_json::from_value::<Vec<f64>>(val.clone())
        .map_err(|e| format!("Invalid 1D array for '{key}': {e}"))
}

fn parse_mat2d(sd: &HashMap<String, Value>, key: &str) -> Result<Vec<Vec<f64>>, String> {
    let val = sd
        .get(key)
        .ok_or_else(|| format!("Missing state_dict key '{key}'"))?;
    serde_json::from_value::<Vec<Vec<f64>>>(val.clone())
        .map_err(|e| format!("Invalid 2D array for '{key}': {e}"))
}

fn parse_dense(sd: &HashMap<String, Value>, prefix: &str) -> Result<DenseLayer, String> {
    Ok(DenseLayer {
        weight: parse_mat2d(sd, &format!("{prefix}.weight"))?,
        bias: parse_vec1d(sd, &format!("{prefix}.bias"))?,
    })
}

fn parse_layernorm(sd: &HashMap<String, Value>, prefix: &str) -> Result<LayerNorm1d, String> {
    Ok(LayerNorm1d {
        weight: parse_vec1d(sd, &format!("{prefix}.weight"))?,
        bias: parse_vec1d(sd, &format!("{prefix}.bias"))?,
    })
}

fn parse_residual_member(
    sd: &HashMap<String, Value>,
    prefix: &str,
    head_name: &str,
) -> Result<ResidualMember, String> {
    let p = |suffix: &str| {
        if prefix.is_empty() {
            suffix.to_string()
        } else {
            format!("{prefix}.{suffix}")
        }
    };
    let input_proj = parse_dense(sd, &p("input_proj"))?;
    let mut blocks = Vec::new();
    let mut idx = 0usize;
    while sd.contains_key(&p(&format!("blocks.{idx}.fc1.weight"))) {
        blocks.push(ResidualBlock {
            norm: parse_layernorm(sd, &p(&format!("blocks.{idx}.norm")))?,
            fc1: parse_dense(sd, &p(&format!("blocks.{idx}.fc1")))?,
            fc2: parse_dense(sd, &p(&format!("blocks.{idx}.fc2")))?,
        });
        idx += 1;
    }
    let final_norm = parse_layernorm(sd, &p("final_norm"))?;
    let head = parse_dense(sd, &p(head_name))?;
    let log_var_head = if sd.contains_key(&p("log_var_head.weight")) {
        Some(parse_dense(sd, &p("log_var_head"))?)
    } else {
        None
    };
    let anchor = parse_vec1d(sd, &p("boussinesq_anchor"))?;
    Ok(ResidualMember {
        input_proj,
        blocks,
        final_norm,
        head,
        log_var_head,
        anchor,
        use_silu: true,
    })
}

fn contract_basis(coeffs: &[f64], basis: &[Mat3; 10], n_basis: usize) -> Mat3 {
    let mut b = ZERO3;
    for (n, &c) in coeffs.iter().enumerate().take(n_basis.min(10)) {
        b = add(b, scale(basis[n], c));
    }
    b
}

/// Exact scaling-consistent effective eddy viscosity nu_t^eff matching b_lin = g1 * S_hat = -(nu_t/k) * S.
pub fn compute_effective_nut(
    g1: f64,
    s: Mat3,
    k: f64,
    epsilon: f64,
    scaling: ScalingMode,
    max_norm: Option<f64>,
) -> f64 {
    let eps_floor = 1.0e-12;
    let k_safe = k.max(eps_floor);
    let eps_safe = epsilon.max(eps_floor);
    let pos_neg_g1 = (-g1).max(0.0);
    let s_norm = frobenius_norm(s);

    match scaling {
        ScalingMode::Ling2016 => {
            let tau = k_safe / eps_safe;
            let cap = match max_norm {
                Some(m) if m > 0.0 => (m / (tau * s_norm).max(eps_floor)).min(1.0),
                _ => 1.0,
            };
            pos_neg_g1 * cap * k_safe * tau
        }
        ScalingMode::Wu2018 => pos_neg_g1 * k_safe / (s_norm + eps_safe / k_safe).max(eps_floor),
    }
}

impl TbnnModel {
    /// Load a TBNN model from a `tbnn_weights.json` (ABI v1.0 / v1.1) file.
    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    /// Parse a TBNN model from an ABI v1.0 / v1.1 JSON string.
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let abi: TbnnAbiJson =
            serde_json::from_str(json_str).map_err(|e| format!("Invalid TBNN JSON ABI: {e}"))?;
        if abi.schema_version != "1.0" && abi.schema_version != "1.1" {
            return Err(format!("Unsupported schema_version '{}'", abi.schema_version));
        }

        let scaling = match abi.scaling.as_str() {
            "ling2016" => ScalingMode::Ling2016,
            "wu2018" => ScalingMode::Wu2018,
            other => return Err(format!("Unknown scaling '{other}'")),
        };
        let inv_norm = match abi.invariant_norm.as_str() {
            "rational" => InvariantNorm::Rational,
            "signed_log" => InvariantNorm::SignedLog,
            "none" => InvariantNorm::None,
            other => return Err(format!("Unknown invariant_norm '{other}'")),
        };
        let is_wu47 = match abi.invariant_set.as_str() {
            "pope5" => false,
            "wu47" => true,
            other => return Err(format!("Unknown invariant_set '{other}'")),
        };

        let sd = &abi.state_dict;
        let weights = match abi.model_name.as_str() {
            "boussinesq" => ModelWeights::Boussinesq {
                c_mu: abi.c_mu,
                n_basis: abi.n_basis,
            },
            "ling_tbnn" => {
                let mut indices: Vec<usize> = sd
                    .keys()
                    .filter_map(|k| {
                        k.strip_prefix("backbone.")
                            .and_then(|s| s.strip_suffix(".weight"))
                            .and_then(|n| n.parse::<usize>().ok())
                    })
                    .collect();
                indices.sort_unstable();
                let mut hidden = Vec::with_capacity(indices.len());
                for idx in indices {
                    hidden.push(parse_dense(sd, &format!("backbone.{idx}"))?);
                }
                let head = parse_dense(sd, "head")?;
                ModelWeights::LingMlp { hidden, head }
            }
            "residual_tbnn" => ModelWeights::Residual {
                members: vec![parse_residual_member(sd, "", "head")?],
            },
            "heteroscedastic_tbnn" => ModelWeights::Residual {
                members: vec![parse_residual_member(sd, "", "coeff_head")?],
            },
            "ensemble_tbnn" => {
                let mut members = Vec::new();
                let mut m = 0usize;
                while sd.contains_key(&format!("members.{m}.input_proj.weight")) {
                    members.push(parse_residual_member(sd, &format!("members.{m}"), "coeff_head")?);
                    m += 1;
                }
                if members.is_empty() {
                    return Err("ensemble_tbnn contains 0 members in state_dict".to_string());
                }
                ModelWeights::Residual { members }
            }
            other => return Err(format!("Unsupported TBNN model_name '{other}'")),
        };

        Ok(Self {
            model_name: abi.model_name,
            is_wu47,
            n_invariants: abi.n_invariants,
            n_basis: abi.n_basis,
            scaling,
            inv_norm,
            max_norm: abi.max_norm,
            standardize: abi.standardize,
            expect_openfoam_grad: abi.expect_openfoam_grad,
            min_log_var: abi.min_log_var,
            max_log_var: abi.max_log_var,
            mean: abi.feature_stats.mean,
            std: abi.feature_stats.std.into_iter().map(|s| s.max(1.0e-6)).collect(),
            weights,
        })
    }

    pub fn predict_coefficients(&self, inv_std: &[f64]) -> Vec<f64> {
        match &self.weights {
            ModelWeights::Boussinesq { c_mu, n_basis } => {
                let mut g = vec![0.0; *n_basis];
                if !g.is_empty() {
                    g[0] = -*c_mu;
                }
                g
            }
            ModelWeights::LingMlp { hidden, head } => {
                let mut h = inv_std.to_vec();
                for layer in hidden {
                    h = layer.forward(&h);
                    for v in &mut h {
                        *v = v.tanh();
                    }
                }
                head.forward(&h)
            }
            ModelWeights::Residual { members } => {
                let m_f = members.len() as f64;
                let mut g_avg = vec![0.0; self.n_basis];
                for mem in members {
                    let (gm, _) =
                        mem.predict_coeffs_and_log_var(inv_std, self.min_log_var, self.max_log_var);
                    for (acc, v) in g_avg.iter_mut().zip(gm.iter()) {
                        *acc += *v / m_f;
                    }
                }
                g_avg
            }
        }
    }

    /// Predict decomposed anisotropy, scaling-consistent `nut_eff`, and UQ stds for a single cell.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_cell(
        &self,
        grad_u: Mat3,
        k: f64,
        epsilon: f64,
        grad_p: Option<Vec3>,
        grad_k: Option<Vec3>,
        u_mean: Option<Vec3>,
        enforce_realizability: bool,
    ) -> TbnnPrediction {
        let g_pope = if self.expect_openfoam_grad {
            transpose(grad_u)
        } else {
            grad_u
        };
        let (s, r) = decompose_grad_u(g_pope, false, true);
        let (s_hat, r_hat) = nondimensionalize_sr(s, r, k, epsilon, self.scaling, self.max_norm);
        let basis = pope_tensor_basis(s_hat, r_hat);

        let raw_inv: Vec<f64> = if self.is_wu47 {
            let gp = grad_p.unwrap_or([0.0; 3]);
            let gk = grad_k.unwrap_or([0.0; 3]);
            let (ap, ak) =
                nondimensionalize_grad_p_k(gp, gk, k, epsilon, u_mean, Some(g_pope), 1.0);
            wu2018_invariants(s_hat, r_hat, ap, ak).to_vec()
        } else {
            pope_invariants(s_hat, r_hat).to_vec()
        };

        let mut features = Vec::with_capacity(raw_inv.len());
        for (i, &val) in raw_inv.iter().enumerate() {
            let mut x = normalize_invariant_scalar(val, self.inv_norm);
            if self.standardize && i < self.mean.len() && i < self.std.len() {
                x = (x - self.mean[i]) / self.std[i];
            }
            features.push(x);
        }

        let (b_total, g1, sigma_epi, sigma_alea) = match &self.weights {
            ModelWeights::Residual { members } => {
                let m = members.len();
                let mut member_b = Vec::with_capacity(m);
                let mut g1_sum = 0.0;
                let mut alea_var_sum = 0.0;
                let mut has_alea = false;

                for mem in members {
                    let (gm, lv) = mem.predict_coeffs_and_log_var(
                        &features,
                        self.min_log_var,
                        self.max_log_var,
                    );
                    g1_sum += gm[0];
                    let mut bm = contract_basis(&gm, &basis, self.n_basis);
                    if enforce_realizability {
                        bm = project_realizable(bm);
                    }
                    member_b.push(bm);
                    if let Some(log_v) = lv {
                        alea_var_sum += log_v.exp();
                        has_alea = true;
                    }
                }

                let m_f = m as f64;
                let mut b_mean = ZERO3;
                for bm in &member_b {
                    b_mean = add(b_mean, scale(*bm, 1.0 / m_f));
                }

                let sigma_epi = if m >= 2 {
                    let mut sum_sq = 0.0;
                    for bm in &member_b {
                        let d = sub(*bm, b_mean);
                        let fn_d = frobenius_norm(d);
                        sum_sq += fn_d * fn_d;
                    }
                    // Per-element RMS of Bessel-corrected variance: sum_sq / (9 * (M - 1))
                    (sum_sq / (9.0 * (m_f - 1.0))).max(1.0e-16).sqrt()
                } else {
                    0.0
                };

                let sigma_alea = if has_alea {
                    (alea_var_sum / m_f).max(1.0e-16).sqrt()
                } else {
                    0.0
                };

                (b_mean, g1_sum / m_f, sigma_epi, sigma_alea)
            }
            _ => {
                let coeffs = self.predict_coefficients(&features);
                let mut bt = contract_basis(&coeffs, &basis, self.n_basis);
                if enforce_realizability {
                    bt = project_realizable(bt);
                }
                (bt, coeffs[0], 0.0, 0.0)
            }
        };

        let b_linear = scale(basis[0], g1);
        let b_nonlinear = sub(b_total, b_linear);
        let nut_eff = compute_effective_nut(g1, s, k, epsilon, self.scaling, self.max_norm);

        TbnnPrediction {
            b_total,
            b_linear,
            b_nonlinear,
            g1,
            nut_eff,
            sigma_epi,
            sigma_alea,
        }
    }

    /// Parallel batch inference over N cells using `rayon`.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_batch(
        &self,
        grad_u: &[Mat3],
        k: &[f64],
        epsilon: &[f64],
        grad_p: Option<&[Vec3]>,
        grad_k: Option<&[Vec3]>,
        u_mean: Option<&[Vec3]>,
        enforce_realizability: bool,
    ) -> Vec<TbnnPrediction> {
        (0..grad_u.len())
            .into_par_iter()
            .map(|i| {
                let gp = grad_p.map(|arr| arr[i]);
                let gk = grad_k.map(|arr| arr[i]);
                let um = u_mean.map(|arr| arr[i]);
                self.predict_cell(grad_u[i], k[i], epsilon[i], gp, gk, um, enforce_realizability)
            })
            .collect()
    }
}
