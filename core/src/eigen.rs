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
//! largest component and the scale's logarithm carried, so that nothing overflows; a value e^80
//! below the surface's or more is 0. In CPS's units, km, km/s and g/cm³, the stresses per unit of
//! the surface's displacement.
//!
//! The compound matrix is sregn96's, whose terms carry the frequency and the wavenumber the
//! amplitudes need (surf96's, scaled for its sign alone, does not). disba's Love waves start the
//! half-space's vector with no displacement, (0, -mu nu) where its decaying wave is (1, -mu nu),
//! which leaves the half-space's top without displacement and the rows above it off: here the
//! wave itself.

use crate::surf96::{
    Model, TOLERANCE, TWO_PI, Wave, dltar, layer_functions, mode_curves, normc, sign,
};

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

/// The scale `normc` divided `values` by, as a logarithm.
fn normalized<const N: usize>(values: &mut [f64; N]) -> f64 {
    normc(values).ln()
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
    let mut sum = 0.0;
    for layer in (0..n - 1).rev() {
        let (p, s) = across(layer, wvno, omega, m);
        let ca = compound(wvno, omega, m.b[layer], m.rho[layer], &p, &s);
        let below = vectors[layer + 1];
        let mut vector = [0.0; 5];
        for (i, value) in vector.iter_mut().enumerate() {
            *value = (0..5).map(|j| below[j] * ca[j][i]).sum();
        }
        sum += p.exponent + s.exponent + normalized(&mut vector);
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
    let mut sum = 0.0;
    for layer in 0..n - 1 {
        let (p, s) = across(layer, wvno, omega, m);
        let aa = haskell(wvno, omega, m.b[layer], m.rho[layer], &p, &s);
        let above = vectors[layer];
        let mut vector = [0.0; 4];
        for (i, value) in vector.iter_mut().enumerate() {
            *value = (0..4).map(|j| aa[i][j] * above[j]).sum();
        }
        sum += p.exponent + normalized(&mut vector);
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
    for layer in (0..n - 1).rev() {
        let xkb = omega / m.b[layer];
        let (cosq, y, z, exponent) = layer_functions((wvno + xkb) * (wvno - xkb), m.d[layer]);
        let mu = m.rho[layer] * m.b[layer] * m.b[layer];
        // The layer's matrix inverted, from its bottom to its top.
        let (u, stress) = (rows[layer + 1][0], rows[layer + 1][1]);
        let mut row = [cosq * u - y / mu * stress, -z * mu * u + cosq * stress];
        exponents[layer] = normalized(&mut row) + exponent;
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

/// The root of `wave`'s period equation at `omega` that the count's `c` stands for (within
/// TOLERANCE of it), bisected on the equation's sign until no float lies between its bounds: at a
/// root within TOLERANCE, a mode that barely moves the surface (held in a soft layer below a stiff
/// one) has its rows, scaled to the surface, off by up to a quarter. `c` where the equation keeps
/// its sign across c ± 2 TOLERANCE, or that span reaches the half-space's S wave.
fn refined(wave: Wave, omega: f64, c: f64, m: &Model) -> f64 {
    let sign_at = |c: f64| sign(dltar(wave, omega / c, omega, m));
    let (mut low, mut high) = (c * (1.0 - 2.0 * TOLERANCE), c * (1.0 + 2.0 * TOLERANCE));
    let below = sign_at(low);
    if high >= m.b[m.b.len() - 1] || sign_at(high) == below {
        return c;
    }
    loop {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            return middle;
        }
        if sign_at(middle) == below {
            low = middle;
        } else {
            high = middle;
        }
    }
}

/// `wave`'s mode `mode` (0: the fundamental) at period `t` (s) of the layered model (km, km/s and
/// g/cm³, top down, the last layer a half-space, every layer solid): its phase velocity, the
/// count's at step `dc` refined (`refined`), and its rows at each layer's top, the displacements
/// then the stresses (Rayleigh waves' horizontal and vertical displacements, vertical and
/// horizontal stresses; Love waves' displacement and stress), the surface's displacement 1 (the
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_poisson_half_space_has_its_known_ellipticity() {
        // A Poisson half-space (Vp = √3 Vs): its Rayleigh wave travels at √(2 - 2/√3) of its Vs
        // whatever the period, its horizontal displacement at the surface ((2 - r) - 2 q s) /
        // (q r) of its vertical one, r its velocity's square over Vs's, q and s its P and S
        // waves' decay over its wavenumber (Lay and Wallace's half-space): 0.6812.
        let (b, rho) = (0.3, 2.0);
        let a = b * 3f64.sqrt();
        let r = 2.0 - 2.0 / 3f64.sqrt();
        let (q, s) = ((1.0 - r / 3.0).sqrt(), (1.0 - r).sqrt());
        let expected = ((2.0 - r) - 2.0 * q * s) / (q * r);
        assert!((expected - 0.6812).abs() < 1e-4);
        for t in [0.01, 0.05, 0.2] {
            let (c, rows) =
                eigenfunctions(t, &[1.0], &[a], &[b], &[rho], 0, Wave::Rayleigh, 0.005).unwrap();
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
        // 4 m of Vs 0.2 km/s over a half-space of 0.45: from the free surface, a mode's
        // displacement is cos(nu z) in the layer and its stress -mu nu sin(nu z), nu its vertical
        // wavenumber; in the half-space a wave decaying with depth, its stress -mu' gamma times
        // its displacement. The interface's row is both, and carried back up the layer it leaves
        // no stress at the surface.
        let (d, b) = ([0.004, 1.0], [0.2, 0.45]);
        let a = b.map(|v| 1.77 * v);
        let rho = a.map(|v| 0.32 * v + 0.77);
        let (mu, mu_below) = (rho[0] * b[0] * b[0], rho[1] * b[1] * b[1]);
        for (t, mode) in [(0.02, 0), (0.05, 0), (0.1, 0), (0.02, 1)] {
            let (c, rows) = eigenfunctions(t, &d, &a, &b, &rho, mode, Wave::Love, 0.005).unwrap();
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
