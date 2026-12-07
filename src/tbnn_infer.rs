//! Native Rust TBNN inference engine loading `tbnn_weights.json` (ABI v1.0) from `cfd-torch-labs`.
//!
//! Supports `boussinesq`, `ling_tbnn`, `residual_tbnn`, `heteroscedastic_tbnn`, and
//! `ensemble_tbnn` with zero LibTorch / Python runtime dependency.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use rayon::prelude::*;
use serde::Deserialize;
use serde_json::Value;

use crate::math3x3::{add, scale, Mat3, Vec3, ZERO3};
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
    anchor: Vec<f64>,
    use_silu: bool,
}

impl ResidualMember {
    fn predict_coeffs(&self, x: &[f64]) -> Vec<f64> {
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
        let h_norm = self.final_norm.forward(&h);
        let mut g = self.head.forward(&h_norm);
        for (gi, ai) in g.iter_mut().zip(self.anchor.iter()) {
            *gi += *ai;
        }
        g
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
    let anchor = parse_vec1d(sd, &p("boussinesq_anchor"))?;
    Ok(ResidualMember {
        input_proj,
        blocks,
        final_norm,
        head,
        anchor,
        use_silu: true,
    })
}

impl TbnnModel {
    /// Load a TBNN model from a `tbnn_weights.json` (ABI v1.0) file.
    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    /// Parse a TBNN model from an ABI v1.0 JSON string.
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let abi: TbnnAbiJson =
            serde_json::from_str(json_str).map_err(|e| format!("Invalid TBNN JSON ABI: {e}"))?;
        if abi.schema_version != "1.0" {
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
                    let gm = mem.predict_coeffs(inv_std);
                    for (acc, v) in g_avg.iter_mut().zip(gm.iter()) {
                        *acc += *v / m_f;
                    }
                }
                g_avg
            }
        }
    }

    /// Predict decomposed anisotropy `(b_total, b_linear, b_nonlinear, g1)` for a single cell.
    pub fn predict_cell(
        &self,
        grad_u: Mat3,
        k: f64,
        epsilon: f64,
        grad_p: Option<Vec3>,
        grad_k: Option<Vec3>,
        enforce_realizability: bool,
    ) -> TbnnPrediction {
        let (s, r) = decompose_grad_u(grad_u, self.expect_openfoam_grad, true);
        let (s_hat, r_hat) = nondimensionalize_sr(s, r, k, epsilon, self.scaling, self.max_norm);
        let basis = pope_tensor_basis(s_hat, r_hat);

        let raw_inv: Vec<f64> = if self.is_wu47 {
            let gp = grad_p.unwrap_or([0.0; 3]);
            let gk = grad_k.unwrap_or([0.0; 3]);
            let (ap, ak) = nondimensionalize_grad_p_k(gp, gk, k, epsilon, None, None, 1.0);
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

        let coeffs = self.predict_coefficients(&features);
        let g1 = coeffs[0];
        let b_linear = scale(basis[0], g1);
        let mut b_nonlinear = ZERO3;
        for n in 1..self.n_basis.min(coeffs.len()) {
            b_nonlinear = add(b_nonlinear, scale(basis[n], coeffs[n]));
        }
        let mut b_total = add(b_linear, b_nonlinear);
        if enforce_realizability {
            b_total = project_realizable(b_total);
        }

        TbnnPrediction {
            b_total,
            b_linear,
            b_nonlinear,
            g1,
        }
    }

    /// Parallel batch inference over N cells using `rayon`.
    pub fn predict_batch(
        &self,
        grad_u: &[Mat3],
        k: &[f64],
        epsilon: &[f64],
        grad_p: Option<&[Vec3]>,
        grad_k: Option<&[Vec3]>,
        enforce_realizability: bool,
    ) -> Vec<TbnnPrediction> {
        (0..grad_u.len())
            .into_par_iter()
            .map(|i| {
                let gp = grad_p.map(|arr| arr[i]);
                let gk = grad_k.map(|arr| arr[i]);
                self.predict_cell(grad_u[i], k[i], epsilon[i], gp, gk, enforce_realizability)
            })
            .collect()
    }
}
