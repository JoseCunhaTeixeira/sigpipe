// Derived from Keurfon Luu's numba port (disba's `_swegn96.py`) of sregn96 and slegn96 (Computer
// Programs in Seismology, R. B. Herrmann), whose license follows.
//
// BSD 3-Clause License
//
// Copyright (c) 2020, Keurfon Luu
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
//
// The notice of Computer Programs in Seismology, which that port carries:
//
//     COMPUTER PROGRAMS IN SEISMOLOGY
//     VOLUME III
//
//     COPYRIGHT 1986, 1991
//     D. R. Russell, R. B. Herrmann
//     Department of Earth and Atmospheric Sciences
//     Saint Louis University
//     221 North Grand Boulevard
//     St. Louis, Missouri 63103
//     U. S. A.

//! A mode's eigenfunctions at a period, as CPS's sregn96 and slegn96 compute them, for solid
//! layers: its phase velocity, the count's root (`surf96::mode_curves`) bisected to the float
//! (`refined`), then its motion and stress at each layer's top. Rayleigh waves': Dunkin's compound
//! vectors from the half-space up (`compound_up`) and Haskell's from the surface down
//! (`haskell_down`), whose products give the displacements and stresses, the vertical displacement
//! 1 at the surface. Love waves': Haskell's 2 x 2 propagation from the half-space's decaying wave
//! up (`love_rows`), the displacement 1 at the surface. Each layer's vector is scaled to its
//! largest component in its own units (`normalize`) and the scale's logarithm carried, so that
//! nothing overflows; a value e^80 below the surface's or more is 0. In SI (m, m/s and kg/m³),
//! the stresses in Pa per metre of the surface's displacement.
//!
//! The compound matrix is sregn96's, whose terms carry the frequency and the wavenumber the
//! amplitudes need (surf96's, scaled for its sign alone, does not). disba's Love waves start the
//! half-space's vector with no displacement, (0, -mu nu) where its decaying wave is (1, -mu nu),
//! which leaves the half-space's top without displacement and the rows above it off: here the
//! wave itself.
//!
//! A mode's energy integrals (`energy_integrals`), I0 to I3 (Aki and Richards' I1 to I4, 2002,
//! §7.4), of its eigenfunctions so scaled: each layer down to the deepest top the motion reaches (a
//! displacement of NEGLIGIBLE_DISPLACEMENT of the surface's) is split into sub-layers at most
//! SUBLAYER_SHARE of the mode's shortest wavelength there thick (its own, or its S wave's in depth
//! where it is faster than the layer's shear velocity), and each sub-layer at its five
//! Gauss-Legendre points, where the rows are computed as at any layer's top; the quadrature gives
//! each sub-layer's integrals within 1e-11 of them. The half-space's are in closed form: its motion
//! is its P and S waves decaying with depth (its S wave alone for Love waves), whose products
//! integrate exactly. The layers under the deepest top the motion reaches are left out, their share
//! of each integral under the square of NEGLIGIBLE_DISPLACEMENT. They give the mode's group
//! velocity exactly (`group_velocity`), at any root a search found (`velocities_of`): the count's,
//! the samplers' forward model's.

use crate::surf96::{
    Model, TWO_PI, VelocityType, Wave, dealt_on, layer_functions, mode_curves, normalize, refined,
};

/// The sub-layers a mode's energy integrals are taken in are at most this share of its shortest
/// wavelength there thick (its own, or its S wave's in depth where it is faster than the layer's
/// shear velocity): five Gauss-Legendre points integrate each within 1e-11.
pub const SUBLAYER_SHARE: f64 = 0.1;
/// The displacement, of the surface's, under which a layer's top holds no motion: the layers
/// under the deepest top where a displacement reaches it are left out of a mode's integrals.
pub const NEGLIGIBLE_DISPLACEMENT: f64 = 1.0e-6;
/// Gauss-Legendre's five points on [-1, 1], increasing, and their weights.
const GAUSS_POINTS: [f64; 5] = [
    -0.906179845938664,
    -0.5384693101056831,
    0.0,
    0.5384693101056831,
    0.906179845938664,
];
const GAUSS_WEIGHTS: [f64; 5] = [
    0.23692688505618908,
    0.47862867049936647,
    0.5688888888888889,
    0.47862867049936647,
    0.23692688505618908,
];

/// A layer's P or S wave across it (`layer_functions`): its cosine, its sine over its vertical
/// wavenumber, that wavenumber times its sine, each scaled by e^(-exponent).
struct Across {
    cosine: f64,
    sine_over: f64,
    times_sine: f64,
    exponent: f64,
}

/// `layer`'s P and S waves at wavenumber `wvno` (`varsv`, an elastic layer).
fn across(layer: usize, wvno: f64, omega: f64, m: &Model) -> (Across, Across) {
    let of = |velocity: f64| {
        let xk = omega / velocity;
        let (cosine, sine_over, times_sine, exponent) =
            layer_functions((wvno + xk) * (wvno - xk), m.d[layer]);
        Across {
            cosine,
            sine_over,
            times_sine,
            exponent,
        }
    };
    (of(m.a[layer]), of(m.b[layer]))
}

/// The scale `normalize` divided `values` by (in `units`), as a logarithm.
fn normalized<const N: usize>(values: &mut [f64; N], units: &[f64; N]) -> f64 {
    normalize(values, units).ln()
}

/// Dunkin's vector of the half-space at wavenumber `wvno` (`evalg`, a solid half-space), the phase
/// velocity below its S wave's.
fn half_space(wvno: f64, omega: f64, m: &Model) -> [f64; 5] {
    let n = m.d.len() - 1;
    let (b, rho) = (m.b[n], m.rho[n]);
    let (wvno2, om2) = (wvno * wvno, omega * omega);
    let (xka, xkb) = (omega / m.a[n], omega / b);
    let ra = ((wvno + xka) * (wvno - xka)).sqrt();
    let rb = ((wvno + xkb) * (wvno - xkb)).sqrt();
    let gam = 2.0 * (b * wvno / omega).powi(2);
    let gamm1 = gam - 1.0;
    let fac = 0.25 / (-rho * rho * om2 * om2 * wvno2 * ra * rb);
    [
        rho * rho * om2 * om2 * (-gam * gam * ra * rb + wvno2 * gamm1 * gamm1) * fac,
        -rho * wvno2 * ra * om2 * fac,
        -rho * (-gam * ra * rb + wvno2 * gamm1) * om2 * wvno * fac,
        rho * wvno2 * rb * om2 * fac,
        wvno2 * (wvno2 - ra * rb) * fac,
    ]
}

/// Haskell's matrix of an elastic layer (`hska`), scaled by e^(-p.exponent).
fn haskell(wvno: f64, omega: f64, b: f64, rho: f64, p: &Across, s: &Across) -> [[f64; 4]; 4] {
    let (wvno2, om2) = (wvno * wvno, omega * omega);
    let dfac = if p.exponent - s.exponent < 70.0 {
        (s.exponent - p.exponent).exp()
    } else {
        0.0
    };
    let (cossv, rsinsv, sinsvr) = (dfac * s.cosine, dfac * s.times_sine, dfac * s.sine_over);
    let (cosp, rsinp, sinpr) = (p.cosine, p.times_sine, p.sine_over);
    let gam = 2.0 * b * b * wvno2 / om2;
    let gamm1 = gam - 1.0;
    let mut aa = [[0.0; 4]; 4];
    aa[0][0] = cossv + gam * (cosp - cossv);
    aa[0][1] = -wvno * gamm1 * sinpr + gam * rsinsv / wvno;
    aa[0][2] = -wvno * (cosp - cossv) / rho / om2;
    aa[0][3] = (wvno2 * sinpr - rsinsv) / rho / om2;
    aa[1][0] = gam * rsinp / wvno - wvno * gamm1 * sinsvr;
    aa[1][1] = cosp - gam * (cosp - cossv);
    aa[1][2] = (-rsinp + wvno2 * sinsvr) / rho / om2;
    aa[1][3] = -aa[0][2];
    aa[2][0] = rho * om2 * gam * gamm1 * (cosp - cossv) / wvno;
    aa[2][1] = rho * om2 * (-gamm1 * gamm1 * sinpr + gam * gam * rsinsv / wvno2);
    aa[2][2] = aa[1][1];
    aa[2][3] = -aa[0][1];
    aa[3][0] = rho * om2 * (gam * gam * rsinp / wvno2 - gamm1 * gamm1 * sinsvr);
    aa[3][1] = -aa[2][0];
    aa[3][2] = -aa[1][0];
    aa[3][3] = aa[0][0];
    aa
}

/// Dunkin's compound matrix of an elastic layer (`dnka`), scaled by e^-(p.exponent +
/// s.exponent).
fn compound(wvno: f64, omega: f64, b: f64, rho: f64, p: &Across, s: &Across) -> [[f64; 5]; 5] {
    let (wvno2, om2) = (wvno * wvno, omega * omega);
    let exa = p.exponent + s.exponent;
    let a0 = if exa < 60.0 { (-exa).exp() } else { 0.0 };
    let (cosp, rsinp, sinpr) = (p.cosine, p.times_sine, p.sine_over);
    let (cossv, rsinsv, sinsvr) = (s.cosine, s.times_sine, s.sine_over);
    let cpcq = cosp * cossv;
    let cpy = cosp * sinsvr;
    let cpz = cosp * rsinsv;
    let cqw = cossv * sinpr;
    let cqx = cossv * rsinp;
    let xy = rsinp * sinsvr;
    let xz = rsinp * rsinsv;
    let wy = sinpr * sinsvr;
    let wz = sinpr * rsinsv;

    let rho2 = rho * rho;
    let gam = 2.0 * b * b * wvno2 / om2;
    let gam2 = gam * gam;
    let gamm1 = gam - 1.0;
    let gamm2 = gamm1 * gamm1;
    let cqww2 = cqw * wvno2;
    let cqxw2 = cqx / wvno2;
    let gg1 = gam * gamm1;
    let a0c = 2.0 * (a0 - cpcq);
    let xz2 = xz / wvno2;
    let gxz2 = gam * xz2;
    let g2xz2 = gam2 * xz2;
    let a0cgg1 = a0c * (gam + gamm1);
    let wy2 = wy * wvno2;
    let g2wy2 = gamm2 * wy2;
    let g1wy2 = gamm1 * wy2;

    let mut ca = [[0.0; 5]; 5];
    let temp = a0c * gg1 + g2xz2 + g2wy2;
    ca[2][2] = a0 + temp + temp;
    ca[0][0] = cpcq - temp;
    ca[0][1] = (-cqx + wvno2 * cpy) / rho / om2;
    let temp = 0.5 * a0cgg1 + gxz2 + g1wy2;
    ca[0][2] = wvno * temp / rho / om2;
    ca[0][3] = (-cqww2 + cpz) / rho / om2;
    let temp = wvno2 * (a0c + wy2) + xz;
    ca[0][4] = -temp / rho2 / om2 / om2;

    ca[1][0] = (-gamm2 * cqw + gam2 * cpz / wvno2) * rho * om2;
    ca[1][1] = cpcq;
    ca[1][2] = (gamm1 * cqww2 - gam * cpz) / wvno;
    ca[1][3] = -wz;
    ca[1][4] = ca[0][3];

    let temp = 0.5 * a0cgg1 * gg1 + gam2 * gxz2 + gamm2 * g1wy2;
    ca[2][0] = -2.0 * temp * rho * om2 / wvno;
    ca[2][1] = -wvno * (gam * cqxw2 - gamm1 * cpy) * 2.0;
    ca[2][3] = -2.0 * ca[1][2];
    ca[2][4] = -2.0 * ca[0][2];

    ca[3][0] = (-gam2 * cqxw2 + gamm2 * cpy) * rho * om2;
    ca[3][1] = -xy;
    ca[3][2] = -0.5 * ca[2][1];
    ca[3][3] = ca[1][1];
    ca[3][4] = ca[0][1];

    let temp = gamm2 * (a0c * gam2 + g2wy2) + gam2 * g2xz2;
    ca[4][0] = -rho2 * om2 * om2 * temp / wvno2;
    ca[4][1] = ca[3][0];
    ca[4][2] = -0.5 * ca[2][0];
    ca[4][3] = ca[1][0];
    ca[4][4] = ca[0][0];
    ca
}

/// Dunkin's vector at each layer's top, from the half-space up (`svup`), each normalized, and the
/// logarithm of what each was divided by, summed from the half-space.
fn compound_up(wvno: f64, omega: f64, m: &Model) -> (Vec<[f64; 5]>, Vec<f64>) {
    let n = m.d.len();
    let mut vectors = vec![[0.0; 5]; n];
    let mut exponents = vec![0.0; n];
    vectors[n - 1] = half_space(wvno, omega, m);
    // Its components' units, L², L T²/rho three times and T⁴/rho², of the half-space's density,
    // the wavenumber and the angular frequency.
    let (rho, om2) = (m.rho[n - 1], omega * omega);
    let middle = 1.0 / (rho * wvno * om2);
    let units = [
        1.0 / (wvno * wvno),
        middle,
        middle,
        middle,
        1.0 / (rho * rho * om2 * om2),
    ];
    let mut sum = 0.0;
    for layer in (0..n - 1).rev() {
        let (p, s) = across(layer, wvno, omega, m);
        let ca = compound(wvno, omega, m.b[layer], m.rho[layer], &p, &s);
        let below = vectors[layer + 1];
        let mut vector = [0.0; 5];
        for (i, value) in vector.iter_mut().enumerate() {
            *value = (0..5).map(|j| below[j] * ca[j][i]).sum();
        }
        sum += p.exponent + s.exponent + normalized(&mut vector, &units);
        exponents[layer] = sum;
        vectors[layer] = vector;
    }
    (vectors, exponents)
}

/// Haskell's vector at each layer's top, from the surface's (1, 0, 0, 0) down (`svdown`), each
/// normalized, and the logarithm of what each was divided by, summed from the surface.
fn haskell_down(wvno: f64, omega: f64, m: &Model) -> (Vec<[f64; 4]>, Vec<f64>) {
    let n = m.d.len();
    let mut vectors = vec![[0.0; 4]; n];
    let mut exponents = vec![0.0; n];
    vectors[0][0] = 1.0;
    // Two displacements, then two stresses, of the half-space's density times omega² / k.
    let stress = m.rho[n - 1] * omega * omega / wvno;
    let units = [1.0, 1.0, stress, stress];
    let mut sum = 0.0;
    for layer in 0..n - 1 {
        let (p, s) = across(layer, wvno, omega, m);
        let aa = haskell(wvno, omega, m.b[layer], m.rho[layer], &p, &s);
        let above = vectors[layer];
        let mut vector = [0.0; 4];
        for (i, value) in vector.iter_mut().enumerate() {
            *value = (0..4).map(|j| aa[i][j] * above[j]).sum();
        }
        sum += p.exponent + normalized(&mut vector, &units);
        exponents[layer + 1] = sum;
        vectors[layer + 1] = vector;
    }
    (vectors, exponents)
}

/// A Rayleigh mode's rows at wavenumber `wvno` (`svfunc`): each layer's top's horizontal and
/// vertical displacements and vertical and horizontal stresses.
fn rayleigh_rows(wvno: f64, omega: f64, m: &Model) -> Vec<Vec<f64>> {
    let n = m.d.len();
    let (cd, up) = compound_up(wvno, omega, m);
    let (vv, down) = haskell_down(wvno, omega, m);
    let f1213 = -cd[0][1];
    let mut rows = vec![vec![0.0; 4]; n];
    rows[0][0] = cd[0][2] / cd[0][1];
    rows[0][1] = 1.0;
    for i in 1..n {
        let ext = down[i] + up[i] - up[0];
        if !(-80.0 < ext && ext < 80.0) {
            continue;
        }
        let [cd1, cd2, cd3, cd5, cd6] = cd[i];
        let cd4 = -cd3;
        let (tz1, tz2, tz3, tz4) = (-vv[i][3], -vv[i][2], vv[i][1], vv[i][0]);
        let fac = ext.exp() / f1213;
        rows[i] = vec![
            (tz2 * cd6 - tz3 * cd5 + tz4 * cd4) * fac,
            (-tz1 * cd6 + tz3 * cd3 - tz4 * cd2) * fac,
            (tz1 * cd5 - tz2 * cd3 + tz4 * cd1) * fac,
            (-tz1 * cd4 + tz2 * cd2 - tz3 * cd1) * fac,
        ];
    }
    rows
}

/// A Love mode's rows at wavenumber `wvno` (`shup` and `shfunc`): each layer's top's displacement
/// and stress, from the half-space's decaying wave (1, -mu nu) up.
fn love_rows(wvno: f64, omega: f64, m: &Model) -> Vec<Vec<f64>> {
    let n = m.d.len();
    let mut rows = vec![vec![0.0; 2]; n];
    let mut exponents = vec![0.0; n];
    let xkb = omega / m.b[n - 1];
    let nu = ((wvno + xkb) * (wvno - xkb)).sqrt();
    rows[n - 1] = vec![1.0, -m.rho[n - 1] * m.b[n - 1] * m.b[n - 1] * nu];
    let units = [1.0, m.rho[n - 1] * omega * omega / wvno];
    for layer in (0..n - 1).rev() {
        let xkb = omega / m.b[layer];
        let (cosq, y, z, exponent) = layer_functions((wvno + xkb) * (wvno - xkb), m.d[layer]);
        let mu = m.rho[layer] * m.b[layer] * m.b[layer];
        // The layer's matrix inverted, from its bottom to its top.
        let (u, stress) = (rows[layer + 1][0], rows[layer + 1][1]);
        let mut row = [cosq * u - y / mu * stress, -z * mu * u + cosq * stress];
        exponents[layer] = normalized(&mut row, &units) + exponent;
        rows[layer] = row.to_vec();
    }
    // Each row in the surface's scale, the surface free of stress, its displacement 1.
    let mut sum = 0.0;
    for i in 1..n {
        sum += exponents[i - 1];
        let fac = if sum < 80.0 { (-sum).exp() } else { 0.0 };
        rows[i].iter_mut().for_each(|value| *value *= fac);
    }
    rows[0][1] = 0.0;
    let surface = rows[0][0];
    rows.iter_mut()
        .flatten()
        .for_each(|value| *value /= surface);
    rows
}

/// `wave`'s mode `mode` (0: the fundamental) at period `t` (s) of the layered model (m, m/s and
/// kg/m³, top down, the last layer a half-space, every layer solid): its phase velocity, the
/// count's at step `dc` refined (surf96's `refined`), and its rows at each layer's top, the
/// displacements then the stresses (Rayleigh waves' horizontal and vertical displacements, vertical
/// and horizontal stresses; Love waves' displacement and stress), the surface's displacement 1 (the
/// vertical one for Rayleigh waves). None where the mode does not exist at `t`, or not below the
/// half-space's S wave.
#[allow(clippy::too_many_arguments)]
pub fn eigenfunctions(
    t: f64,
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    mode: usize,
    wave: Wave,
    dc: f64,
) -> Option<(f64, Vec<Vec<f64>>)> {
    let counted = mode_curves(&[t], d, a, b, rho, mode, wave, dc)[mode][0];
    if !(counted > 0.0 && counted < b[b.len() - 1]) {
        return None;
    }
    let omega = TWO_PI / t;
    let m = Model::new(d, a, b, rho);
    let c = refined(wave, omega, counted, &m);
    let rows = match wave {
        Wave::Rayleigh => rayleigh_rows(omega / c, omega, &m),
        Wave::Love => love_rows(omega / c, omega, &m),
    };
    Some((c, rows))
}

/// `wave`'s mode `mode` at period `t` (s) of the layered model, as `eigenfunctions` takes it: its
/// phase velocity (m/s, the count's at step `dc` refined) and its energy integrals I0 to I3 (the
/// module's), for its eigenfunctions as `eigenfunctions` gives them, in SI (kg/m³ times m, m/s and
/// their products), I2 0 for Love waves. Rayleigh waves' I0 = ½∫rho (r1² + r2²) dz,
/// I1 = ½∫[(lambda + 2 mu) r1² + mu r2²] dz, I2 = ∫(lambda r1 r2' - mu r2 r1') dz and I3 =
/// ½∫[(lambda + 2 mu) r2'² + mu r1'²] dz, r1 and r2 the horizontal and vertical displacements in
/// Aki and Richards' signs; Love waves' I0 = ½∫rho l1² dz, I1 = ½∫mu l1² dz and I3 = ½∫mu l1'² dz.
/// None where the mode does not exist at `t`, or not below the half-space's S wave.
#[allow(clippy::too_many_arguments)]
pub fn energy_integrals(
    t: f64,
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    mode: usize,
    wave: Wave,
    dc: f64,
) -> Option<(f64, [f64; 4])> {
    let counted = mode_curves(&[t], d, a, b, rho, mode, wave, dc)[mode][0];
    integrals_at(wave, t, counted, &Model::new(d, a, b, rho))
}

/// `energy_integrals` of `wave`'s mode whose phase velocity a search found as `found` (m/s, within
/// TOLERANCE of its root, the count's or the samplers') at period `t` (s) of the model `m`: its
/// root refined (`refined`) and its integrals there. None where `found` is no mode (0) or not
/// below the half-space's S wave.
fn integrals_at(wave: Wave, t: f64, found: f64, m: &Model) -> Option<(f64, [f64; 4])> {
    let (d, a, b, rho) = (m.d, m.a, m.b, m.rho);
    if !(found > 0.0 && found < b[b.len() - 1]) {
        return None;
    }
    let omega = TWO_PI / t;
    let c = refined(wave, omega, found, m);
    let wvno = omega / c;
    let displacements = match wave {
        Wave::Rayleigh => 2,
        Wave::Love => 1,
    };
    let reached = rows_of(wave, wvno, omega, m)
        .iter()
        .rposition(|row| {
            row[..displacements]
                .iter()
                .any(|value| value.abs() >= NEGLIGIBLE_DISPLACEMENT)
        })
        .unwrap_or(0);
    // The layers split: each into sub-layers, each sub-layer into pieces between its top, its
    // Gauss points and its bottom, a piece's top a point of the quadrature (its index among the
    // pieces).
    let n = d.len();
    let (mut thicknesses, mut parents, mut points) = (Vec::new(), Vec::new(), Vec::new());
    for (layer, &thickness) in d.iter().enumerate().take(n - 1) {
        if layer > reached {
            thicknesses.push(thickness);
            parents.push(layer);
            continue;
        }
        // Where the mode is faster than the layer's shear velocity its S wave swings in depth at
        // k √(c²/β² - 1), up to many times k.
        let swing = ((c / b[layer]).powi(2) - 1.0).max(1.0).sqrt();
        let count = (thickness * swing / (SUBLAYER_SHARE * c * t))
            .ceil()
            .max(1.0);
        let h = thickness / count;
        for _ in 0..count as usize {
            let mut at = 0.0;
            for (point, weight) in GAUSS_POINTS.iter().zip(GAUSS_WEIGHTS) {
                let depth = 0.5 * h * (1.0 + point);
                thicknesses.push(depth - at);
                parents.push(layer);
                points.push((thicknesses.len(), layer, 0.5 * h * weight));
                at = depth;
            }
            thicknesses.push(h - at);
            parents.push(layer);
        }
    }
    thicknesses.push(d[n - 1]);
    parents.push(n - 1);
    let [sa, sb, srho] =
        [a, b, rho].map(|values| parents.iter().map(|&i| values[i]).collect::<Vec<f64>>());
    let rows = rows_of(
        wave,
        wvno,
        omega,
        &Model::new(&thicknesses, &sa, &sb, &srho),
    );
    let mut integrals = [0.0; 4];
    for (piece, layer, weight) in points {
        let products = products(
            wave,
            &rows[piece],
            &rows[piece],
            wvno,
            a[layer],
            b[layer],
            rho[layer],
        );
        for (integral, product) in integrals.iter_mut().zip(products) {
            *integral += weight * product;
        }
    }
    if reached == n - 1 {
        let below = half_space_integrals(wave, &rows[rows.len() - 1], wvno, omega, m);
        for (integral, part) in integrals.iter_mut().zip(below) {
            *integral += part;
        }
    }
    Some((c, integrals))
}

/// The group velocity (m/s) of `wave`'s mode whose phase velocity a search found as `found` (m/s,
/// within TOLERANCE of its root) at period `t` (s) of the model `m`, from its energy integrals at
/// its root refined: U = (I1 + I2 / 2k) / (c I0) (Aki and Richards 2002, §7.4), exact to the
/// quadrature's 1e-11 where a difference of phase velocities is not; 0 where `found` is no mode (0)
/// or not below the half-space's S wave, where the mode has no energy integrals.
fn group_velocity(wave: Wave, t: f64, found: f64, m: &Model) -> f64 {
    integrals_at(wave, t, found, m).map_or(0.0, |(c, [i0, i1, i2, _])| {
        let wvno = TWO_PI / (t * c);
        (i1 + i2 / (2.0 * wvno)) / (c * i0)
    })
}

/// The velocities of `velocity_type` at the periods `t` (s) of `wave`'s modes whose phase
/// velocities a search found there as `phase` (m/s, a row a mode, 0 where a mode does not exist),
/// on the layered model (m, m/s and kg/m³, top down, the last layer a half-space, every layer
/// solid): `phase` itself, or the modes' group velocities (`group_velocity`), the periods dealt to
/// `threads` threads (1 or more), the same bits whatever their number; 0 where a mode does not
/// exist or not below the half-space's S wave.
#[allow(clippy::too_many_arguments)]
pub fn velocities_of(
    velocity_type: VelocityType,
    threads: usize,
    t: &[f64],
    phase: Vec<Vec<f64>>,
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    wave: Wave,
) -> Vec<Vec<f64>> {
    if velocity_type == VelocityType::Phase {
        return phase;
    }
    let m = Model::new(d, a, b, rho);
    let by_period = dealt_on(threads, t.len(), |_: &mut (), k| {
        phase
            .iter()
            .map(|row| group_velocity(wave, t[k], row[k], &m))
            .collect::<Vec<f64>>()
    });
    (0..phase.len())
        .map(|n| by_period.iter().map(|velocities| velocities[n]).collect())
        .collect()
}

/// `energy_integrals` at each period of `t` on `threads` threads (1 or more), the periods dealt to
/// them in turn: the same bits whatever their number.
#[allow(clippy::too_many_arguments)]
pub fn energy_integrals_on(
    threads: usize,
    t: &[f64],
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    mode: usize,
    wave: Wave,
    dc: f64,
) -> Vec<Option<(f64, [f64; 4])>> {
    dealt_on(threads, t.len(), |_: &mut (), k| {
        energy_integrals(t[k], d, a, b, rho, mode, wave, dc)
    })
}

/// `wave`'s rows at wavenumber `wvno` of the model `m`, at each layer's top.
fn rows_of(wave: Wave, wvno: f64, omega: f64, m: &Model) -> Vec<Vec<f64>> {
    match wave {
        Wave::Rayleigh => rayleigh_rows(wvno, omega, m),
        Wave::Love => love_rows(wvno, omega, m),
    }
}

/// The integrands of I0 to I3 for the states `y` and `z` (rows) of a layer of P and S velocities
/// `a` and `b` and density `rho` at wavenumber `wvno`, bilinear and symmetric: the integrands
/// themselves where `y` is `z`. A state's slopes in depth are the equations of motion's: Rayleigh
/// waves' horizontal displacement's -k uz + tr / mu and vertical one's (k lambda ur + tz) /
/// (lambda + 2 mu), in the rows' signs (Aki and Richards' r1, -r2, -r4, r3); Love waves' tr / mu.
fn products(wave: Wave, y: &[f64], z: &[f64], wvno: f64, a: f64, b: f64, rho: f64) -> [f64; 4] {
    let mu = rho * b * b;
    match wave {
        Wave::Love => [
            0.5 * rho * y[0] * z[0],
            0.5 * mu * y[0] * z[0],
            0.0,
            0.5 * y[1] * z[1] / mu,
        ],
        Wave::Rayleigh => {
            let longitudinal = rho * a * a;
            let lame = longitudinal - 2.0 * mu;
            let slopes = |s: &[f64]| {
                (
                    -wvno * s[1] + s[3] / mu,
                    (wvno * lame * s[0] + s[2]) / longitudinal,
                )
            };
            let ((yr, yz), (zr, zz)) = (slopes(y), slopes(z));
            [
                0.5 * rho * (y[0] * z[0] + y[1] * z[1]),
                0.5 * (longitudinal * y[0] * z[0] + mu * y[1] * z[1]),
                0.5 * (-lame * (y[0] * zz + z[0] * yz) + mu * (y[1] * zr + z[1] * yr)),
                0.5 * (longitudinal * yz * zz + mu * yr * zr),
            ]
        }
    }
}

/// I0 to I3 over the half-space of `m` under its top's state `top`: its waves decaying with depth
/// as e^(-nu z), P's and S's (S's alone for Love waves), whose amplitudes the top's displacements
/// give and whose products integrate to their values over the sum of their decays.
fn half_space_integrals(wave: Wave, top: &[f64], wvno: f64, omega: f64, m: &Model) -> [f64; 4] {
    let n = m.d.len() - 1;
    let (a, b, rho) = (m.a[n], m.b[n], m.rho[n]);
    let (mu, lame) = (rho * b * b, rho * a * a - 2.0 * rho * b * b);
    let decay = |velocity: f64| {
        let xk = omega / velocity;
        ((wvno + xk) * (wvno - xk)).sqrt()
    };
    let (nu_p, nu_s) = (decay(a), decay(b));
    // Each wave: its amplitude, its state at the top for an amplitude of 1, its decay.
    let waves = match wave {
        Wave::Love => vec![(top[0], vec![1.0, -mu * nu_s], nu_s)],
        Wave::Rayleigh => {
            let determinant = nu_p * nu_s - wvno * wvno;
            vec![
                (
                    (-wvno * top[0] - nu_s * top[1]) / determinant,
                    vec![
                        wvno,
                        -nu_p,
                        (lame + 2.0 * mu) * nu_p * nu_p - lame * wvno * wvno,
                        -2.0 * mu * wvno * nu_p,
                    ],
                    nu_p,
                ),
                (
                    (nu_p * top[0] + wvno * top[1]) / determinant,
                    vec![
                        nu_s,
                        -wvno,
                        2.0 * mu * wvno * nu_s,
                        -mu * (nu_s * nu_s + wvno * wvno),
                    ],
                    nu_s,
                ),
            ]
        }
    };
    let mut integrals = [0.0; 4];
    for (amplitude, y, decay_y) in &waves {
        for (other, z, decay_z) in &waves {
            let products = products(wave, y, z, wvno, a, b, rho);
            for (integral, product) in integrals.iter_mut().zip(products) {
                *integral += amplitude * other * product / (decay_y + decay_z);
            }
        }
    }
    integrals
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three layers over a half-space (m, m/s, kg/m³): Vp 1.77 Vs, densities rising with depth.
    fn layered() -> [Vec<f64>; 4] {
        let d = vec![2.0, 4.0, 3.0, 1_000.0];
        let b = vec![150.0, 250.0, 200.0, 600.0];
        let a: Vec<f64> = b.iter().map(|v| 1.77 * v).collect();
        let rho = vec![1_700.0, 1_800.0, 1_900.0, 2_000.0];
        [d, a, b, rho]
    }

    #[test]
    fn a_modes_energy_integrals_hold_rayleighs_principle() {
        // At a mode's root, w² I0 = k² I1 + k I2 + I3 (Aki and Richards, 2002, §7.4): each of its
        // four integrals and the root itself, to the float's rounding.
        let [d, a, b, rho] = layered();
        let mut checked = 0;
        for wave in [Wave::Rayleigh, Wave::Love] {
            for t in [0.004, 0.01, 0.025, 0.1] {
                for mode in 0..3 {
                    let Some((c, [i0, i1, i2, i3])) =
                        energy_integrals(t, &d, &a, &b, &rho, mode, wave, 5.0)
                    else {
                        continue;
                    };
                    let (omega, wvno) = (TWO_PI / t, TWO_PI / (t * c));
                    let strain = wvno * wvno * i1 + wvno * i2 + i3;
                    let kinetic = omega * omega * i0;
                    let what = format!("{wave:?} {t} s, mode {mode}");
                    assert!((strain - kinetic).abs() <= 1e-10 * kinetic, "{what}");
                    assert!(i0 > 0.0 && i1 > 0.0 && i3 >= 0.0, "{what}");
                    if wave == Wave::Love {
                        assert_eq!(i2, 0.0, "{what}");
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked >= 12, "{checked} modes checked");
    }

    #[test]
    fn a_modes_energy_integrals_hold_where_it_swings_faster_in_depth_than_along() {
        // In a slow layer a mode much faster than its shear velocity swings in depth at k·√(c²/β²
        // - 1), many times its wavenumber: its sub-layers follow that wavelength, not its own.
        let (d, b) = ([30.0, 1_000.0], [100.0, 1_000.0]);
        let a = b.map(|value| 1.77 * value);
        let rho = [1_600.0, 2_000.0];
        let mut fast = 0;
        for wave in [Wave::Rayleigh, Wave::Love] {
            for t in [0.1, 0.05, 1.0 / 30.0, 0.02] {
                for mode in 0.. {
                    let Some((c, [i0, i1, i2, i3])) =
                        energy_integrals(t, &d, &a, &b, &rho, mode, wave, 5.0)
                    else {
                        break;
                    };
                    let (omega, wvno) = (TWO_PI / t, TWO_PI / (t * c));
                    let strain = wvno * wvno * i1 + wvno * i2 + i3;
                    let kinetic = omega * omega * i0;
                    let what = format!("{wave:?} {t} s, mode {mode} at {c} m/s");
                    assert!((strain - kinetic).abs() <= 1e-10 * kinetic, "{what}");
                    fast += usize::from(c > 3.0 * b[0]);
                }
            }
        }
        assert!(
            fast >= 15,
            "{fast} modes over 3 times the layer's shear velocity"
        );
    }

    #[test]
    fn a_half_spaces_rayleigh_wave_carries_its_energy_at_its_phase_velocity() {
        // A half-space's Rayleigh wave does not disperse: its group velocity, (I1 + I2 / 2k) /
        // (c I0), is its phase velocity, its two waves' integrals in closed form.
        let (b, rho) = (300.0, 2_000.0);
        let a = b * 3f64.sqrt();
        for t in [0.01, 0.05, 0.2] {
            let (c, [i0, i1, i2, _]) =
                energy_integrals(t, &[1_000.0], &[a], &[b], &[rho], 0, Wave::Rayleigh, 5.0)
                    .unwrap();
            let wvno = TWO_PI / (t * c);
            let group = (i1 + i2 / (2.0 * wvno)) / (c * i0);
            assert!((group - c).abs() <= 1e-12 * c, "{t} s: {group} against {c}");
        }
    }

    #[test]
    fn a_half_spaces_group_velocity_is_its_phase_velocity_from_any_search() {
        // A Poisson half-space's Rayleigh wave does not disperse: its group velocity, from its
        // energy integrals at the count's or the samplers' roots refined, is its phase velocity,
        // c = √(2 - 2/√3) Vs, to the quadrature's precision.
        let vs = 300.0;
        let periods: Vec<f64> = (1..=30).map(|k| 1.0 / (80.0 - 2.5 * k as f64)).collect();
        let (d, a, b, rho) = ([1_000.0], [3.0_f64.sqrt() * vs], [vs], [2_000.0]);
        let expected = (2.0 - 2.0 / 3.0_f64.sqrt()).sqrt() * vs;
        let counted = mode_curves(&periods, &d, &a, &b, &rho, 0, Wave::Rayleigh, 5.0);
        let located =
            crate::surf96::located_curves(&periods, &d, &a, &b, &rho, 0, Wave::Rayleigh, 5.0);
        for phase in [counted, located] {
            let group = velocities_of(
                VelocityType::Group,
                1,
                &periods,
                phase,
                &d,
                &a,
                &b,
                &rho,
                Wave::Rayleigh,
            );
            for value in &group[0] {
                assert!(
                    (value - expected).abs() <= 1e-10 * expected,
                    "{value} {expected}"
                );
            }
        }
    }

    #[test]
    fn a_group_velocity_is_missing_where_its_mode_is_or_is_not_below_the_half_space() {
        // No mode (0), or a velocity at or above the half-space's Vs, where a mode leaks into it
        // and has no energy integrals: no group velocity (0); phase velocities given back as they
        // are; the same bits on any number of threads.
        let [d, a, b, rho] = layered();
        let periods = [0.02, 0.05, 0.1];
        let counted = mode_curves(&periods, &d, &a, &b, &rho, 1, Wave::Rayleigh, 5.0);
        let mut phase = counted.clone();
        phase[0][1] = 0.0;
        phase[1][2] = b[b.len() - 1];
        let group = |threads: usize, phase: Vec<Vec<f64>>| {
            velocities_of(
                VelocityType::Group,
                threads,
                &periods,
                phase,
                &d,
                &a,
                &b,
                &rho,
                Wave::Rayleigh,
            )
        };
        let one = group(1, phase.clone());
        assert_eq!((one[0][1], one[1][2]), (0.0, 0.0));
        assert!(one[0][0] > 0.0 && one[0][2] > 0.0 && one[1][0] > 0.0);
        assert_eq!(group(3, phase.clone()), one);
        let given = velocities_of(
            VelocityType::Phase,
            1,
            &periods,
            counted.clone(),
            &d,
            &a,
            &b,
            &rho,
            Wave::Rayleigh,
        );
        assert_eq!(given, counted);
    }

    #[test]
    fn love_energy_integrals_of_a_layer_over_a_half_space_are_their_closed_forms() {
        // 4 m of Vs 200 m/s over a half-space of 450: the displacement cos(nu z) in the layer
        // and cos(nu h) e^(-gamma (z - h)) below it, whose squares and slopes' squares integrate
        // in closed form.
        let (d, b) = ([4.0, 1_000.0], [200.0, 450.0]);
        let a = b.map(|v| 1.77 * v);
        let rho = [1_800.0, 2_000.0];
        let mu = [0, 1].map(|i| rho[i] * b[i] * b[i]);
        for (t, mode) in [(0.02, 0), (0.05, 0), (0.1, 0), (0.02, 1)] {
            let (c, found) = energy_integrals(t, &d, &a, &b, &rho, mode, Wave::Love, 5.0).unwrap();
            let omega = TWO_PI / t;
            let nu = omega * (1.0 / (b[0] * b[0]) - 1.0 / (c * c)).sqrt();
            let gamma = omega * (1.0 / (c * c) - 1.0 / (b[1] * b[1])).sqrt();
            let h = d[0];
            let (squares, slopes) = (
                h / 2.0 + (2.0 * nu * h).sin() / (4.0 * nu),
                nu * nu * (h / 2.0 - (2.0 * nu * h).sin() / (4.0 * nu)),
            );
            let below = (nu * h).cos().powi(2) / (2.0 * gamma);
            let expected = [
                0.5 * (rho[0] * squares + rho[1] * below),
                0.5 * (mu[0] * squares + mu[1] * below),
                0.0,
                0.5 * (mu[0] * slopes + mu[1] * gamma * gamma * below),
            ];
            for (index, (value, closed)) in found.iter().zip(expected).enumerate() {
                assert!(
                    (value - closed).abs() <= 1e-10 * closed.abs(),
                    "{t} s, mode {mode}, I{index}: {value} against {closed}"
                );
            }
        }
    }

    #[test]
    fn a_mode_missing_at_a_period_has_no_energy_integrals() {
        // Mode 1 of 4 m of 200 m/s over 450 m/s exists above its cut-off alone.
        let (d, b) = ([4.0, 1_000.0], [200.0, 450.0]);
        let a = b.map(|v| 1.77 * v);
        let rho = [1_800.0, 2_000.0];
        assert!(energy_integrals(0.2, &d, &a, &b, &rho, 1, Wave::Rayleigh, 5.0).is_none());
        assert!(energy_integrals(0.01, &d, &a, &b, &rho, 1, Wave::Rayleigh, 5.0).is_some());
    }

    #[test]
    fn energy_integrals_are_the_same_bits_on_any_threads() {
        let [d, a, b, rho] = layered();
        let t: Vec<f64> = (1..40).map(|k| 0.01 * f64::from(k)).collect(); // past mode 1's cut-off
        let on_one = energy_integrals_on(1, &t, &d, &a, &b, &rho, 1, Wave::Rayleigh, 5.0);
        for threads in [2, 5, 64] {
            let on_more =
                energy_integrals_on(threads, &t, &d, &a, &b, &rho, 1, Wave::Rayleigh, 5.0);
            assert_eq!(on_more, on_one, "{threads} threads");
        }
        assert!(on_one.iter().any(Option::is_some) && on_one.iter().any(Option::is_none));
    }

    #[test]
    fn a_poisson_half_space_has_its_known_ellipticity() {
        // A Poisson half-space (Vp = √3 Vs): its Rayleigh wave travels at √(2 - 2/√3) of its Vs
        // whatever the period, its horizontal displacement at the surface ((2 - r) - 2 q s) /
        // (q r) of its vertical one, r its velocity's square over Vs's, q and s its P and S
        // waves' decay over its wavenumber (Lay and Wallace's half-space): 0.6812.
        let (b, rho) = (300.0, 2_000.0);
        let a = b * 3f64.sqrt();
        let r = 2.0 - 2.0 / 3f64.sqrt();
        let (q, s) = ((1.0 - r / 3.0).sqrt(), (1.0 - r).sqrt());
        let expected = ((2.0 - r) - 2.0 * q * s) / (q * r);
        assert!((expected - 0.6812).abs() < 1e-4);
        for t in [0.01, 0.05, 0.2] {
            let (c, rows) =
                eigenfunctions(t, &[1_000.0], &[a], &[b], &[rho], 0, Wave::Rayleigh, 5.0).unwrap();
            assert!((c - r.sqrt() * b).abs() <= 1e-12 * c, "{t} s: {c}");
            assert_eq!(rows[0][1], 1.0);
            let ellipticity = rows[0][0].abs();
            assert!(
                (ellipticity - expected).abs() <= 1e-9 * expected,
                "{t} s: {ellipticity} against {expected}"
            );
        }
    }

    #[test]
    fn love_eigenfunctions_of_a_layer_over_a_half_space_hold_no_stress_at_the_surface() {
        // 4 m of Vs 200 m/s over a half-space of 450: from the free surface, a mode's
        // displacement is cos(nu z) in the layer and its stress -mu nu sin(nu z), nu its vertical
        // wavenumber; in the half-space a wave decaying with depth, its stress -mu' gamma times
        // its displacement. The interface's row is both, and carried back up the layer it leaves
        // no stress at the surface.
        let (d, b) = ([4.0, 1_000.0], [200.0, 450.0]);
        let a = b.map(|v| 1.77 * v);
        let rho = [1_800.0, 2_000.0];
        let (mu, mu_below) = (rho[0] * b[0] * b[0], rho[1] * b[1] * b[1]);
        for (t, mode) in [(0.02, 0), (0.05, 0), (0.1, 0), (0.02, 1)] {
            let (c, rows) = eigenfunctions(t, &d, &a, &b, &rho, mode, Wave::Love, 5.0).unwrap();
            let omega = TWO_PI / t;
            let nu = omega * (1.0 / (b[0] * b[0]) - 1.0 / (c * c)).sqrt();
            let gamma = omega * (1.0 / (c * c) - 1.0 / (b[1] * b[1])).sqrt();
            let (cosine, sine) = ((nu * d[0]).cos(), (nu * d[0]).sin());
            let what = format!("{t} s, mode {mode}");
            assert_eq!(rows[0], vec![1.0, 0.0], "{what}");
            let [u, stress] = [rows[1][0], rows[1][1]];
            assert!((u - cosine).abs() <= 1e-9, "{what}: {u} against {cosine}");
            assert!(
                (stress + mu * nu * sine).abs() <= 1e-9 * mu * nu,
                "{what}: {stress} against {}",
                -mu * nu * sine
            );
            assert!(
                (stress + mu_below * gamma * u).abs() <= 1e-9 * mu_below * gamma,
                "{what}"
            );
            let left = mu * nu * sine * u + cosine * stress;
            assert!(
                left.abs() <= 1e-9 * mu * nu,
                "{what}: {left} at the surface"
            );
        }
    }
}
