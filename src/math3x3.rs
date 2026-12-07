//! Stack-allocated 3x3 tensor and 3D vector algebra in `f64` (zero heap allocations).

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

pub const ZERO3: Mat3 = [[0.0; 3]; 3];
pub const EYE3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
pub fn add(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

#[inline]
pub fn sub(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][j] - b[i][j];
        }
    }
    out
}

#[inline]
pub fn scale(a: Mat3, s: f64) -> Mat3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][j] * s;
        }
    }
    out
}

#[inline]
pub fn transpose(a: Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
pub fn mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub fn matvec(a: Mat3, v: Vec3) -> Vec3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

#[inline]
pub fn trace(a: Mat3) -> f64 {
    a[0][0] + a[1][1] + a[2][2]
}

#[inline]
pub fn deviatoric(a: Mat3) -> Mat3 {
    let t = trace(a) / 3.0;
    let mut out = a;
    out[0][0] -= t;
    out[1][1] -= t;
    out[2][2] -= t;
    out
}

#[inline]
pub fn symmetrize(a: Mat3) -> Mat3 {
    let mut out = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = 0.5 * (a[i][j] + a[j][i]);
        }
    }
    out
}

#[inline]
pub fn frobenius_norm(a: Mat3) -> f64 {
    let mut sum = 0.0;
    for row in &a {
        for &v in row {
            sum += v * v;
        }
    }
    sum.sqrt()
}

#[inline]
pub fn vec3_norm(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Antisymmetric Levi-Civita dual: (A_v)_ij = -epsilon_ijk v_k.
#[inline]
pub fn skew_from_vec(v: Vec3) -> Mat3 {
    [
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ]
}

#[inline]
pub fn det3(a: Mat3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

#[inline]
pub fn from_flat9(slice: &[f64]) -> Mat3 {
    [
        [slice[0], slice[1], slice[2]],
        [slice[3], slice[4], slice[5]],
        [slice[6], slice[7], slice[8]],
    ]
}

#[inline]
pub fn to_flat9(a: Mat3) -> [f64; 9] {
    [
        a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2],
    ]
}
