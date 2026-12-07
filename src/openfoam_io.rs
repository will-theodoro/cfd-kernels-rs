//! High-speed parallel OpenFOAM ASCII internalField reader & writer.

use std::fs;
use std::path::Path;

use rayon::prelude::*;

#[derive(Debug, Clone)]
pub enum OpenFoamField {
    Scalar(Vec<f64>),
    Vector(Vec<[f64; 3]>),
    SymmTensor(Vec<[f64; 9]>),
    Tensor(Vec<[f64; 9]>),
}

fn strip_cpp_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    while i < n {
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(n);
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn voigt6_to_mat9(v: &[f64]) -> [f64; 9] {
    [
        v[0], v[1], v[2], // row 0: xx, xy, xz
        v[1], v[3], v[4], // row 1: xy, yy, yz
        v[2], v[4], v[5], // row 2: xz, yz, zz
    ]
}

fn transpose_flat9(a: &[f64]) -> [f64; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

fn parse_float_tokens_parallel(body: &str) -> Result<Vec<f64>, String> {
    let lines: Vec<&str> = body.lines().filter(|l| !l.trim().is_empty()).collect();
    let parsed_lines: Result<Vec<Vec<f64>>, String> = lines
        .par_iter()
        .map(|line| {
            let mut vals = Vec::new();
            for tok in line.split(|c: char| c.is_whitespace() || c == '(' || c == ')') {
                if !tok.is_empty() {
                    let v = tok
                        .parse::<f64>()
                        .map_err(|e| format!("Failed parsing float '{tok}': {e}"))?;
                    vals.push(v);
                }
            }
            Ok(vals)
        })
        .collect();

    let chunks = parsed_lines?;
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut flat = Vec::with_capacity(total);
    for chunk in chunks {
        flat.extend_from_slice(&chunk);
    }
    Ok(flat)
}

/// Read an OpenFOAM ASCII `internalField` (`uniform` or `nonuniform List<...>`).
pub fn read_openfoam_internal_field(
    path: &Path,
    n_cells_if_uniform: Option<usize>,
    transpose_tensor: bool,
) -> Result<OpenFoamField, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Could not read OpenFOAM field '{}': {e}", path.display()))?;
    let clean = strip_cpp_comments(&raw);

    let key_idx = clean
        .find("internalField")
        .ok_or_else(|| format!("Missing 'internalField' in '{}'", path.display()))?;
    let rest = clean[key_idx + "internalField".len()..].trim_start();

    if let Some(after_nonuni) = rest.strip_prefix("nonuniform") {
        let after_list = after_nonuni
            .trim_start()
            .strip_prefix("List<")
            .ok_or_else(|| "Expected 'List<...>' after nonuniform".to_string())?;
        let gt_idx = after_list
            .find('>')
            .ok_or_else(|| "Missing closing '>' in List<...>".to_string())?;
        let kind = after_list[..gt_idx].trim();
        let after_kind = after_list[gt_idx + 1..].trim_start();

        let open_paren = after_kind
            .find('(')
            .ok_or_else(|| "Missing '(' opening nonuniform list".to_string())?;
        let count: usize = after_kind[..open_paren]
            .trim()
            .parse()
            .map_err(|e| format!("Invalid cell count: {e}"))?;

        let after_open = &after_kind[open_paren + 1..];
        let semi_idx = after_open
            .find(';')
            .ok_or_else(|| "Missing terminating ';' after nonuniform list".to_string())?;
        let before_semi = after_open[..semi_idx].trim_end();
        let close_paren = before_semi
            .rfind(')')
            .ok_or_else(|| "Missing closing ')' for nonuniform list".to_string())?;
        let body = &before_semi[..close_paren];

        let nums = parse_float_tokens_parallel(body)?;
        let width = match kind {
            "scalar" => 1,
            "vector" => 3,
            "symmTensor" => 6,
            "tensor" => 9,
            other => return Err(format!("Unsupported OpenFOAM field kind '{other}'")),
        };
        if nums.len() != count * width {
            return Err(format!(
                "Malformed OpenFOAM {kind} field: expected {} floats, got {}",
                count * width,
                nums.len()
            ));
        }

        return match kind {
            "scalar" => Ok(OpenFoamField::Scalar(nums)),
            "vector" => Ok(OpenFoamField::Vector(nums.as_chunks::<3>().0.to_vec())),
            "symmTensor" => Ok(OpenFoamField::SymmTensor(
                nums.as_chunks::<6>()
                    .0
                    .iter()
                    .map(|c| voigt6_to_mat9(c))
                    .collect(),
            )),
            "tensor" => Ok(OpenFoamField::Tensor(
                nums.as_chunks::<9>()
                    .0
                    .iter()
                    .map(|c| {
                        if transpose_tensor {
                            transpose_flat9(c)
                        } else {
                            *c
                        }
                    })
                    .collect(),
            )),
            _ => unreachable!(),
        };
    }

    if let Some(after_uni) = rest.strip_prefix("uniform") {
        let n = n_cells_if_uniform.ok_or_else(|| {
            "Uniform OpenFOAM field requires n_cells_if_uniform to expand".to_string()
        })?;
        let semi = after_uni
            .find(';')
            .ok_or_else(|| "Missing ';' after uniform internalField".to_string())?;
        let nums = parse_float_tokens_parallel(&after_uni[..semi])?;
        return match nums.len() {
            1 => Ok(OpenFoamField::Scalar(vec![nums[0]; n])),
            3 => Ok(OpenFoamField::Vector(vec![[nums[0], nums[1], nums[2]]; n])),
            6 => Ok(OpenFoamField::SymmTensor(vec![voigt6_to_mat9(&nums); n])),
            9 => {
                let mat = if transpose_tensor {
                    transpose_flat9(&nums)
                } else {
                    [
                        nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], nums[6], nums[7],
                        nums[8],
                    ]
                };
                Ok(OpenFoamField::Tensor(vec![mat; n]))
            }
            w => Err(format!("Unsupported uniform value width {w}")),
        };
    }

    Err(format!(
        "Unsupported internalField specification in '{}'",
        path.display()
    ))
}

/// Write a symmetric (N, 9) tensor field as an OpenFOAM ASCII `volSymmTensorField`.
pub fn write_openfoam_symm_tensor_field(
    path: &Path,
    tensors_flat9: &[[f64; 9]],
    object_name: &str,
    dimensions: &str,
    location: &str,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating dirs: {e}"))?;
    }
    let mut out = String::with_capacity(tensors_flat9.len() * 88 + 512);
    out.push_str(
        "/*--------------------------------*- C++ -*----------------------------------*\\\n\
         | Generated by cfd-kernels-rs (Rust OpenFOAM ASCII Field Bridge)              |\n\
         \\*---------------------------------------------------------------------------*/\n\
         FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volSymmTensorField;\n",
    );
    out.push_str(&format!(
        "    location    \"{location}\";\n    object      {object_name};\n}}\n\
         // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n\
         dimensions      {dimensions};\n\n\
         internalField   nonuniform List<symmTensor>\n{}\n(\n",
        tensors_flat9.len()
    ));

    for m in tensors_flat9 {
        let xx = m[0];
        let xy = 0.5 * (m[1] + m[3]);
        let xz = 0.5 * (m[2] + m[6]);
        let yy = m[4];
        let yz = 0.5 * (m[5] + m[7]);
        let zz = m[8];
        out.push_str(&format!(
            "({xx:.8e} {xy:.8e} {xz:.8e} {yy:.8e} {yz:.8e} {zz:.8e})\n"
        ));
    }
    out.push_str(
        ")\n;\n\nboundaryField\n{\n    \".*\"\n    {\n        type            zeroGradient;\n    }\n}\n",
    );

    fs::write(path, out).map_err(|e| format!("Failed writing '{}': {e}", path.display()))
}
