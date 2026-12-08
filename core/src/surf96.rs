// Derived from Keurfon Luu's numba port of surf96 (Computer Programs in Seismology,
// R. B. Herrmann), whose license follows.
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
// The notice of Computer Programs in Seismology, which that port carries:
//
//     COMPUTER PROGRAMS IN SEISMOLOGY
//     VOLUME IV
//
//     COPYRIGHT 1986, 1991
//     D. R. Russell, R. B. Herrmann
//     Department of Earth and Atmospheric Sciences
//     Saint Louis University
//     221 North Grand Boulevard
//     St. Louis, Missouri 63103
//     U. S. A.

//! Phase and group velocities of Rayleigh and Love waves in a layered model: surf96's period
//! equations (Dunkin's compound matrices for Rayleigh waves, Thomson-Haskell propagation for Love
//! waves), a count of their roots, and a group velocity from the phase velocities at two periods
//! about its own (`group_velocities`), as surf96 computes it.
//!
//! Each period is searched on its own (`mode_curves`). Its period equation is sampled from surf96's
//! floor up to its top, the fastest Vs, by the caller's step `dc` (TOLERANCE of the top at least),
//! where modes crowd at each π/4 of the layers' vertical phase, π/8 for Love waves (a mode adds
//! about π to it: `Scan::next_sample`), and at the half-space's velocities, the equation's cusps;
//! each sign change is refined by Illinois' regula falsi (the secant through the bracket's ends,
//! the end kept twice in a row weighed half, a halving where the secant leaves the bracket) until
//! the bracket is TOLERANCE of the root wide, and root n is mode n. Where layers' P and S waves
//! both decay by FACTOR_DECAY or more, the Rayleigh-wave equation is about the product of factors,
//! the resonances of the waveguides under those layers and the modes of the layers above them
//! (`Factor`); where two factors change sign within a step, so that the equation's sign need not,
//! it is sampled between their zeros (`changes`). Steps where roots may hide in pairs are sampled
//! again on a grid FINE_VELOCITY_STEP_M_PER_S apart (`Scan::flag`), and a pair closer than that is
//! found where the samples dip toward zero, by locating the dip's minimum (`Scan::pairs_in_dips`).
//! Up to the half-space's Vs the roots found are then checked against a count of the roots below a
//! velocity, which holds however close two roots lie: Love waves' by their vector's half-turns
//! (`Scan::love_check`), Rayleigh waves' by Wittrick and Williams' count on the layers' stiffness
//! matrices (`modes_below`, `Scan::rayleigh_check`); a step holding more than the roots found in it
//! is halved until each shows its sign change (`Scan::split`). A sign change across a pole is no
//! root (`root_at`). Every loop of the count ends: the grids' steps are TOLERANCE of the top at
//! least, and the samples where modes crowd rise by TOLERANCE of their velocity (but to a cusp);
//! each step is sampled again, split, and each dip searched once at most; and each search is
//! bounded.
//!
//! The samplers' forward model (`located_curves`) takes a shortcut: each root located from the
//! roots at the period before by the modes below a velocity (`Isolated`; Love waves' by their
//! half-turns), the period scanned where that count cannot vouch for them. Below the half-space's
//! Vs it is the count's but where a Rayleigh mode's branch folds back among the roots asked, a pair
//! that count does not see: that took a high Vp/Vs and a deep Vs drop together, not seen with Vp
//! 1.77 times Vs, the seismic inversion's ratio. At or above a slower half-space's Vs (a layer
//! faster than it), its scan starts above the roots located and the count's at the floor, and
//! either can miss a pair closer than its step there: a higher mode may then differ (modes 1 and 2,
//! about one model in 12,000 at 1.77 and drops to 0.8, by up to 11 %).

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_8, PI};
use std::mem::take;

pub(crate) const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
/// A root is refined until its bracket is this share of it wide.
pub const TOLERANCE: f64 = 1.0e-6;

/// The surface wave whose period equation is solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave {
    Rayleigh,
    Love,
}

/// What a curve's velocities are: its phase velocities, or its group velocities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VelocityType {
    Phase,
    Group,
}

/// A layered model in m, m/s and kg/m³, top down, the last layer a half-space; `llw` is 0
/// when the top layer is water (no S wave), -1 otherwise.
pub(crate) struct Model<'a> {
    pub(crate) d: &'a [f64],
    pub(crate) a: &'a [f64],
    pub(crate) b: &'a [f64],
    pub(crate) rho: &'a [f64],
    llw: isize,
}

impl<'a> Model<'a> {
    pub(crate) fn new(d: &'a [f64], a: &'a [f64], b: &'a [f64], rho: &'a [f64]) -> Self {
        Model {
            d,
            a,
            b,
            rho,
            llw: if b[0] <= 0.0 { 0 } else { -1 },
        }
    }
}

/// The sign of `x`: 0 at 0, NaN for NaN.
pub(crate) fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// `vector` divided by its largest component in `units`, each component's own (of the
/// half-space's density, the wavenumber and the angular frequency: the largest is no unit's, and
/// the period equations' magnitudes, which tell their roots from their poles, depend on no unit),
/// by 1 where that is below 1e-40; gives what it divided by.
pub(crate) fn normalize<const N: usize>(vector: &mut [f64; N], units: &[f64; N]) -> f64 {
    let mut t1 = 0.0_f64;
    for (value, unit) in vector.iter().zip(units) {
        t1 = t1.max((value / unit).abs());
    }
    if t1 < 1.0e-40 {
        t1 = 1.0;
    }
    for value in vector.iter_mut() {
        *value /= t1;
    }
    t1
}

/// A layer's eigenfunction products, for the compound matrices.
struct Products {
    w: f64,
    cosp: f64,
    a0: f64,
    cpcq: f64,
    cpy: f64,
    cpz: f64,
    cqw: f64,
    cqx: f64,
    xy: f64,
    xz: f64,
    wy: f64,
    wz: f64,
}

/// The layer's P- and S-wave eigenfunctions (cosP, sinP, cosQ, sinQ, as the phase velocity is
/// below, at or above each wave's velocity) and their products.
#[allow(clippy::too_many_arguments)]
fn var(p: f64, q: f64, ra: f64, rb: f64, wvno: f64, xka: f64, xkb: f64, dpth: f64) -> Products {
    let mut pex = 0.0;
    let (cosp, w, x);
    if wvno < xka {
        let sinp = p.sin();
        w = sinp / ra;
        x = -ra * sinp;
        cosp = p.cos();
    } else if wvno == xka {
        cosp = 1.0;
        w = dpth;
        x = 0.0;
    } else {
        pex = p;
        let fac = if p < 16.0 { (-2.0 * p).exp() } else { 0.0 };
        cosp = (1.0 + fac) * 0.5;
        let sinp = (1.0 - fac) * 0.5;
        w = sinp / ra;
        x = ra * sinp;
    }

    let mut sex = 0.0;
    let (cosq, y, z);
    if wvno < xkb {
        let sinq = q.sin();
        y = sinq / rb;
        z = -rb * sinq;
        cosq = q.cos();
    } else if wvno == xkb {
        cosq = 1.0;
        y = dpth;
        z = 0.0;
    } else {
        sex = q;
        let fac = if q < 16.0 { (-2.0 * q).exp() } else { 0.0 };
        cosq = (1.0 + fac) * 0.5;
        let sinq = (1.0 - fac) * 0.5;
        y = sinq / rb;
        z = rb * sinq;
    }

    let exa = pex + sex;
    Products {
        w,
        cosp,
        a0: if exa < 60.0 { (-exa).exp() } else { 0.0 },
        cpcq: cosp * cosq,
        cpy: cosp * y,
        cpz: cosp * z,
        cqw: cosq * w,
        cqx: cosq * x,
        xy: x * y,
        xz: x * z,
        wy: w * y,
        wz: w * z,
    }
}

/// Dunkin's compound matrix of a layer.
fn dnka(ca: &mut [[f64; 5]; 5], wvno2: f64, gam: f64, gammk: f64, rho: f64, v: &Products) {
    let gamm1 = gam - 1.0;
    let twgm1 = gam + gamm1;
    let gmgmk = gam * gammk;
    let gmgm1 = gam * gamm1;
    let gm1sq = gamm1 * gamm1;

    let rho2 = rho * rho;
    let a0pq = v.a0 - v.cpcq;
    let t = -2.0 * wvno2;

    ca[0][0] = v.cpcq - 2.0 * gmgm1 * a0pq - gmgmk * v.xz - wvno2 * gm1sq * v.wy;
    ca[0][1] = (wvno2 * v.cpy - v.cqx) / rho;
    ca[0][2] = -(twgm1 * a0pq + gammk * v.xz + wvno2 * gamm1 * v.wy) / rho;
    ca[0][3] = (v.cpz - wvno2 * v.cqw) / rho;
    ca[0][4] = -(2.0 * wvno2 * a0pq + v.xz + wvno2 * wvno2 * v.wy) / rho2;

    ca[1][0] = (gmgmk * v.cpz - gm1sq * v.cqw) * rho;
    ca[1][1] = v.cpcq;
    ca[1][2] = gammk * v.cpz - gamm1 * v.cqw;
    ca[1][3] = -v.wz;
    ca[1][4] = ca[0][3];

    ca[3][0] = (gm1sq * v.cpy - gmgmk * v.cqx) * rho;
    ca[3][1] = -v.xy;
    ca[3][2] = gamm1 * v.cpy - gammk * v.cqx;
    ca[3][3] = ca[1][1];
    ca[3][4] = ca[0][1];

    ca[4][0] = -(2.0 * gmgmk * gm1sq * a0pq + gmgmk * gmgmk * v.xz + gm1sq * gm1sq * v.wy) * rho2;
    ca[4][1] = ca[3][0];
    ca[4][2] =
        -(gammk * gamm1 * twgm1 * a0pq + gam * gammk * gammk * v.xz + gamm1 * gm1sq * v.wy) * rho;
    ca[4][3] = ca[1][0];
    ca[4][4] = ca[0][0];

    ca[2][0] = t * ca[4][2];
    ca[2][1] = t * ca[3][2];
    ca[2][2] = v.a0 + 2.0 * (v.cpcq - ca[0][0]);
    ca[2][3] = t * ca[1][2];
    ca[2][4] = t * ca[0][2];
}

/// The Rayleigh-wave period equation at wavenumber `wvno`: Dunkin's matrices from the
/// half-space up.
fn dltar4(wvno: f64, omega: f64, m: &Model) -> f64 {
    rayleigh(wvno, omega, m, None)
}

/// A factor of the Rayleigh-wave period equation. Where a layer's P and S waves both decay by
/// FACTOR_DECAY or more, its compound matrix is within e^(-2 x decay) of rank one (rank one past
/// 16, where surf96 drops the decaying terms): the vector above it, normalized, is the layer's own
/// vector times the sign of the projection of the vector below on it, which the layers below give
/// (their resonances, seen through the layer). The equation is then the product of that sign and of
/// what the layers above make of the layer's vector, its magnitude that of the latter alone. Each
/// such layer's factor carries the signs of those below, so that it depends on the layers between
/// it and the next one down alone and is continuous; the last (`layer` usize::MAX) is the layers'
/// above the shallowest one. The equation changes sign where a factor does, whatever the others do.
#[derive(Clone, Copy)]
struct Factor {
    layer: usize,
    value: f64,
}

#[cfg(test)]
thread_local! {
    /// The period equations' and the modes' counts' evaluations: the test of the samplers'
    /// cost.
    static EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One more evaluation (`EVALUATIONS`), in the tests only.
#[cfg(test)]
fn evaluated() {
    EVALUATIONS.with(|count| count.set(count.get() + 1));
}

/// `dltar4`, and with `factors` the factors it is the product of (`Factor`), from the deepest.
fn rayleigh(wvno: f64, omega: f64, m: &Model, mut factors: Option<&mut Vec<Factor>>) -> f64 {
    #[cfg(test)]
    evaluated();
    let n = m.d.len();
    let omega = omega.max(1.0e-4);
    let wvno2 = wvno * wvno;
    let mut xka = omega / m.a[n - 1];
    let mut xkb = omega / m.b[n - 1];
    let mut ra = ((wvno + xka) * (wvno - xka).abs()).sqrt();
    let mut rb = ((wvno + xkb) * (wvno - xkb).abs()).sqrt();
    let t = m.b[n - 1] / omega;

    // The half-space's E matrix.
    let gammk = 2.0 * t * t;
    let gam = gammk * wvno2;
    let gamm1 = gam - 1.0;
    let rho1 = m.rho[n - 1];
    let units = [rho1 * rho1, rho1 * wvno, rho1, rho1 * wvno, wvno2];
    let mut e = [
        rho1 * rho1 * (gamm1 * gamm1 - gam * gammk * ra * rb),
        -rho1 * ra,
        rho1 * (gamm1 - gammk * ra * rb),
        rho1 * rb,
        wvno2 - ra * rb,
    ];
    let mut ca = [[0.0_f64; 5]; 5];

    let mut q = 0.0;
    let mut below = 1.0; // the sign the factors below carry up
    let mut layer = n as isize - 2;
    while layer > m.llw {
        let i = layer as usize;
        xka = omega / m.a[i];
        xkb = omega / m.b[i];
        let t = m.b[i] / omega;
        let gammk = 2.0 * t * t;
        let gam = gammk * wvno2;
        ra = ((wvno + xka) * (wvno - xka).abs()).sqrt();
        rb = ((wvno + xkb) * (wvno - xkb).abs()).sqrt();

        let dpth = m.d[i];
        let p = ra * dpth;
        q = rb * dpth;
        let products = var(p, q, ra, rb, wvno, xka, xkb, dpth);
        dnka(&mut ca, wvno2, gam, gammk, m.rho[i], &products);

        let mut ee = [0.0_f64; 5];
        for (column, value) in ee.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (row, e_row) in e.iter().enumerate() {
                sum += e_row * ca[row][column];
            }
            *value = sum;
        }
        if let Some(out) = factors.as_deref_mut() {
            // Rank one, the matrix is w v^T with v_1 w_1 = cos P cos Q = 1/4 > 0, so that the
            // vector's second component has the projection's sign.
            if wvno > xka && wvno > xkb && p.min(q) >= FACTOR_DECAY {
                out.push(Factor {
                    layer: i,
                    value: below * ee[1],
                });
                below = if ee[1] < 0.0 { -1.0 } else { 1.0 };
            }
        }
        // Each vector scaled but the top's, whose first component is the equation: scaled, it
        // would stand at its largest wherever it is, and fall to its roots within a hair of them.
        if layer > m.llw + 1 {
            normalize(&mut ee, &units);
        }
        e = ee;
        layer -= 1;
    }

    let del = if m.llw == 0 {
        xka = omega / m.a[0];
        ra = ((wvno + xka) * (wvno - xka).abs()).sqrt();
        let dpth = m.d[0];
        let p = ra * dpth;
        let products = var(p, q, ra, 1.0e-8, wvno, xka, xkb, dpth);
        products.cosp * e[0] - m.rho[0] * products.w * e[1]
    } else {
        e[0]
    };
    if let Some(out) = factors {
        out.push(Factor {
            layer: usize::MAX,
            value: below * del,
        });
    }
    del
}

/// A wave's functions across a layer `dpth` thick, as `var` has them, of its vertical
/// wavenumber's square `squared` (positive where the wave decays): its cosine, its sine over the
/// wavenumber, the wavenumber times its sine (negative where the wave propagates), the three
/// scaled by e^(-exponent) so as not to overflow, and that exponent, the decay (0 where it
/// propagates).
pub(crate) fn layer_functions(squared: f64, dpth: f64) -> (f64, f64, f64, f64) {
    let r = squared.abs().sqrt();
    let p = r * dpth;
    if squared == 0.0 {
        (1.0, dpth, 0.0, 0.0)
    } else if squared > 0.0 {
        let fac = (-2.0 * p).exp();
        let sine = 0.5 * (1.0 - fac);
        (0.5 * (1.0 + fac), sine / r, r * sine, p)
    } else {
        let sine = p.sin();
        (p.cos(), sine / r, -r * sine, 0.0)
    }
}

/// The eigenvalues below zero of the symmetric matrix [[a, b], [b, d]]; NaN where it is not finite.
fn negatives(a: f64, b: f64, d: f64) -> f64 {
    let det = a * d - b * b;
    if !det.is_finite() {
        f64::NAN
    } else if det < 0.0 {
        1.0
    } else if a + d < 0.0 {
        2.0
    } else {
        0.0
    }
}

/// The multiples of π below `phase`, of the parity the sign of its sine says (`positive`), so that
/// the two agree to the last float.
fn half_turns(phase: f64, positive: bool) -> f64 {
    let turns = (phase / PI).floor();
    if (turns % 2.0 == 0.0) == positive {
        turns
    } else if phase / PI - turns < 0.5 {
        turns - 1.0
    } else {
        turns + 1.0
    }
}

/// The Rayleigh modes slower than the velocity omega / `wvno`, itself no faster than the
/// half-space's Vs (NaN above it, where the half-space's waves no longer decay, and where a
/// matrix is singular or not finite): Wittrick and Williams' count (1971) on the layers'
/// stiffness matrices (Kausel and Roesset, 1981), which relate the displacements of a layer's two
/// faces to the tractions on them. From the half-space up, the stiffness the ground below an
/// interface shows there is carried through each layer. The modes are, layer by layer, those of
/// the layer with its two faces held and the eigenvalues below zero of its bottom's stiffness on
/// the ground below it; and at the top those of the free surface's stiffness. A layer's modes
/// with its faces held are its modes with the horizontal displacement held and no normal
/// traction, where its two waves part (the half-turns of the P wave's phase, and those of the S
/// wave's and one more), less the eigenvalues below zero of its stiffness to the vertical
/// displacements then let go. A water layer on top is a load on the vertical displacement, its
/// modes with its bottom held added. As the velocity rises the count grows by one at each root,
/// however close the roots, and falls by one at a root whose group velocity is negative: what
/// the half-turns are to Love waves (`love_propagation`).
fn modes_below(wvno: f64, omega: f64, m: &Model) -> f64 {
    #[cfg(test)]
    evaluated();
    let n = m.d.len();
    let wvno2 = wvno * wvno;
    let (xka, xkb) = (omega / m.a[n - 1], omega / m.b[n - 1]);
    if wvno < xkb {
        return f64::NAN;
    }
    // The half-space's stiffness [[za, zb], [zb, zd]] (horizontal, vertical): its waves decay.
    let ra = ((wvno + xka) * (wvno - xka)).sqrt() / wvno;
    let rb = ((wvno + xkb) * (wvno - xkb)).sqrt() / wvno;
    let weight = m.rho[n - 1] * omega * omega / wvno;
    let shear = 2.0 * wvno * m.rho[n - 1] * m.b[n - 1] * m.b[n - 1];
    let scale = weight / (1.0 - ra * rb);
    let (mut za, mut zb, mut zd) = (scale * ra, scale - shear, scale * rb);

    let mut modes = 0.0;
    let mut layer = n as isize - 2;
    while layer > m.llw {
        let i = layer as usize;
        layer -= 1;
        let dpth = m.d[i];
        if dpth == 0.0 {
            continue;
        }
        let (xka, xkb) = (omega / m.a[i], omega / m.b[i]);
        let (pa, pb) = ((wvno + xka) * (wvno - xka), (wvno + xkb) * (wvno - xkb));
        let (cosp, w, x, p_exponent) = layer_functions(pa, dpth);
        let (cosq, y, z, s_exponent) = layer_functions(pb, dpth);
        let (pex, sex) = ((-p_exponent).exp(), (-s_exponent).exp());
        let (one, cpcq) = (pex * sex, cosp * cosq);
        // What the layer's stiffness is over: zero at its modes with both faces held.
        let (pp, qq) = (wvno2 * w * y, x * z / wvno2);
        let held = 2.0 * (one - cpcq) + pp + qq;
        let weight = m.rho[i] * omega * omega / wvno;
        let shear = 2.0 * wvno * m.rho[i] * m.b[i] * m.b[i];
        let scale = weight / held;
        // The layer's stiffness: [[ka, kb], [kb, kd]] at its top, the same with -kb at its
        // bottom, and [[ca, -cb], [cb, cd]] from its bottom's displacements to its top's tractions.
        let ka = scale * (wvno * cosp * y - cosq * x / wvno);
        let kd = scale * (wvno * cosq * w - cosp * z / wvno);
        let ke = scale * (cpcq - one - qq);
        let kb = ke - shear + weight;
        let ca = scale * (x * sex / wvno - wvno * y * pex);
        let cd = scale * (z * pex / wvno - wvno * w * sex);
        let cb = scale * (cosp * sex - cosq * pex);
        // Near its modes with both faces held (and where it is very thin) the layer's stiffness
        // is large, and the ground's below shows through what its terms cancel to: the count
        // cannot say where the rounding of `held` takes more than a thousandth of that.
        let rounding = f64::EPSILON * (one.max(cpcq.abs()) + pp.abs() + qq.abs());
        let largest = [ka, kd, ke, ca, cd, cb]
            .iter()
            .fold(0.0_f64, |x, k| x.max(k.abs()));
        if largest * rounding > 1.0e-3 * held.abs() * weight.max(shear) || held == 0.0 {
            return f64::NAN;
        }

        // Its modes with its faces held: the half-turns' parity is the sines' signs, which the
        // determinant w z held of the stiffness to the vertical displacements carries too.
        if pa < 0.0 {
            modes += half_turns((-pa).sqrt() * dpth, w > 0.0);
        }
        if pb < 0.0 {
            modes += half_turns((-pb).sqrt() * dpth, z < 0.0) + 1.0;
        }
        modes -= if (w < 0.0) ^ (z < 0.0) ^ (held < 0.0) {
            1.0
        } else if kd < 0.0 {
            2.0
        } else {
            0.0
        };
        // Its bottom on the ground below, and the stiffness the two show at its top.
        let (ma, mb, md) = (ka + za, zb - kb, kd + zd);
        modes += negatives(ma, mb, md);
        let det = ma * md - mb * mb;
        let through = |u: (f64, f64), v: (f64, f64)| {
            (u.0 * (md * v.0 - mb * v.1) + u.1 * (ma * v.1 - mb * v.0)) / det
        };
        let (across, down) = ((ca, -cb), (cb, cd));
        (za, zb, zd) = (
            ka - through(across, across),
            kb - through(across, down),
            kd - through(down, down),
        );
    }

    if m.llw == 0 {
        let xka = omega / m.a[0];
        let pa = (wvno + xka) * (wvno - xka);
        let (cosp, w, _, _) = layer_functions(pa, m.d[0]);
        zd -= m.rho[0] * omega * omega * w / cosp;
        if pa < 0.0 {
            modes += half_turns((-pa).sqrt() * m.d[0] + FRAC_PI_2, cosp > 0.0);
        }
    }
    Some(modes + negatives(za, zb, zd))
        .filter(|modes| modes.is_finite())
        .unwrap_or(f64::NAN)
}

/// The modes of `wave` slower than the velocity omega / `wvno`, itself no faster than the
/// half-space's Vs (NaN above it, and where the count cannot say): the Rayleigh modes below it
/// (`modes_below`), or the Love waves' half-turns (`love_propagation`), -1 below the slowest
/// layer's Vs, where every layer's S wave decays, and one more at each root above it.
fn modes_below_of(wave: Wave, wvno: f64, omega: f64, m: &Model) -> f64 {
    match wave {
        Wave::Rayleigh => modes_below(wvno, omega, m),
        Wave::Love if wvno < omega / m.b[m.b.len() - 1] => f64::NAN,
        Wave::Love => love_propagation(wvno, omega, m, true).1 + 1.0,
    }
}

/// The Love-wave period equation at wavenumber `wvno`: Thomson-Haskell propagation from the
/// half-space up.
fn dltar1(wvno: f64, omega: f64, m: &Model) -> f64 {
    love_propagation(wvno, omega, m, false).0
}

/// The angle equal to `wrapped` (mod 2π) closest to `old`.
fn closest(old: f64, wrapped: f64) -> f64 {
    old + (wrapped - old + PI).rem_euclid(2.0 * PI) - PI
}

/// The Love waves' Thomson-Haskell propagation from the half-space up at wavenumber `wvno`: the
/// period equation (the surface vector's first component, normalized) and, with `count`, the
/// vector's half-turns. Its angle is unwrapped through the layers: in a layer's own scaling (e1
/// against mu nu e2) it turns by exactly the layer's vertical phase where the S wave propagates,
/// and stays within its sector where the wave decays, rescalings moving it within its quadrant.
/// Counted from the equation's zero, the half-turns grow by one at each root below the
/// half-space's Vs, however close the roots (Sturm's count).
fn love_propagation(wvno: f64, omega: f64, m: &Model, count: bool) -> (f64, f64) {
    #[cfg(test)]
    evaluated();
    let n = m.d.len();
    let beta = m.b[n - 1];
    let xkb = omega / beta;
    let rb = ((wvno + xkb) * (wvno - xkb).abs()).sqrt();
    let mut e1 = m.rho[n - 1] * rb;
    let mut e2 = 1.0 / (beta * beta);
    let units = [m.rho[n - 1] * wvno, wvno * wvno / (omega * omega)];
    // The half-space's vector, in its own scaling (e1 against mu nu e2), lies at π/4: also at
    // its Vs, where nu is 0 (the limit either side).
    let mut angle = FRAC_PI_4;

    let mut layer = n as isize - 2;
    while layer > m.llw {
        let i = layer as usize;
        let beta = m.b[i];
        let xmu = m.rho[i] * beta * beta;
        let xkb = omega / beta;
        let rb = ((wvno + xkb) * (wvno - xkb).abs()).sqrt();
        let q = m.d[i] * rb;
        if count {
            angle = closest(angle, (xmu * rb * e2).atan2(e1));
        }

        let (cosq, y, z);
        if wvno < xkb {
            let sinq = q.sin();
            y = sinq / rb;
            z = -rb * sinq;
            cosq = q.cos();
        } else if wvno == xkb {
            cosq = 1.0;
            y = m.d[i];
            z = 0.0;
        } else {
            let fac = if q < 16.0 { (-2.0 * q).exp() } else { 0.0 };
            cosq = (1.0 + fac) * 0.5;
            let sinq = (1.0 - fac) * 0.5;
            y = sinq / rb;
            z = rb * sinq;
        }

        let mut vector = [e1 * cosq + e2 * xmu * z, e1 * y / xmu + e2 * cosq];
        if layer > m.llw + 1 {
            normalize(&mut vector, &units); // the top's not, as Rayleigh waves'
        }
        [e1, e2] = vector;
        if count {
            angle = if wvno < xkb {
                angle + q
            } else {
                closest(angle, (xmu * rb * e2).atan2(e1))
            };
        }
        layer -= 1;
    }
    (e1, ((angle - FRAC_PI_2) / PI).floor())
}

/// The period equation of `wave` at wavenumber `wvno` and angular frequency `omega`.
pub(crate) fn dltar(wave: Wave, wvno: f64, omega: f64, m: &Model) -> f64 {
    match wave {
        Wave::Rayleigh => dltar4(wvno, omega, m),
        Wave::Love => dltar1(wvno, omega, m),
    }
}

/// The root bracketed by `c1` and `c2` (the period equation `del1` and `del2` there), by
/// Illinois' regula falsi, until the bracket is TOLERANCE of its end wide.
#[allow(clippy::too_many_arguments)]
fn refine(wave: Wave, omega: f64, c1: f64, c2: f64, del1: f64, del2: f64, m: &Model) -> f64 {
    regula_falsi(|c| dltar(wave, omega / c, omega, m), (c1, del1), (c2, del2))
}

/// The zero of `f` bracketed by `(c1, del1)` and `(c2, del2)` (velocities and `f` there), by
/// Illinois' regula falsi (the secant through the bracket's ends, the end kept twice in a row
/// weighed half, a halving where the secant leaves the bracket), until the bracket is TOLERANCE
/// of its end wide: a hundred steps at most.
fn regula_falsi(
    mut f: impl FnMut(f64) -> f64,
    (mut c1, mut del1): (f64, f64),
    (mut c2, mut del2): (f64, f64),
) -> f64 {
    let mut c3 = 0.5 * (c1 + c2);
    let mut side = 0_i8;
    for _ in 0..100 {
        if del2 != del1 {
            c3 = (c1 * del2 - c2 * del1) / (del2 - del1);
        }
        let (low, high) = (c1.min(c2), c1.max(c2));
        if !(low < c3 && c3 < high) {
            c3 = 0.5 * (c1 + c2);
        }
        let del3 = f(c3);
        if del3 == 0.0 {
            break;
        }
        if sign(del3) * sign(del1) < 0.0 {
            c2 = c3;
            del2 = del3;
            if side == -1 {
                del1 *= 0.5;
            }
            side = -1;
        } else {
            c1 = c3;
            del1 = del3;
            if side == 1 {
                del2 *= 0.5;
            }
            side = 1;
        }
        if (c1 - c2).abs() <= TOLERANCE * c1 {
            break;
        }
    }
    c3
}

/// A half-space's Rayleigh velocity (P- and S-wave velocities `a` and `b`), the search's start.
fn gtsolh(a: f64, b: f64) -> f64 {
    let mut c = 0.95 * b;
    for _ in 0..5 {
        let gamma = b / a;
        let kappa = c / b;
        let k2 = kappa * kappa;
        let gk2 = (gamma * kappa) * (gamma * kappa);
        let fac1 = (1.0 - gk2).sqrt();
        let fac2 = (1.0 - k2).sqrt();
        let fr = (2.0 - k2) * (2.0 - k2) - 4.0 * fac1 * fac2;
        let mut frp = -4.0 * (2.0 - k2) * kappa;
        frp += 4.0 * fac2 * gamma * gamma * kappa / fac1;
        frp += 4.0 * fac1 * kappa / fac2;
        frp /= b;
        c -= fr / frp;
    }
    c
}

/// The step (m/s) the count samples again by where roots may hide within one of the caller's
/// steps, two or more whose sign changes cancel (`Scan::flag`).
pub const FINE_VELOCITY_STEP_M_PER_S: f64 = 0.2;
/// A layer slower in shear than this (m/s) is a fluid's: its P velocity bounds the count.
const FLUID_SHEAR_VELOCITY_M_PER_S: f64 = 10.0;
/// A sign change whose equation, on the floats either side of it, is more than this many times
/// what it is 8 tolerances below is a pole's (`root_at`).
const POLE: f64 = 1.0e3;

/// The decay (vertical phase) both waves of a layer reach for the count to read the Rayleigh-wave
/// equation's factors there (`Factor`) and sample it between their zeros (`changes`): the layer's
/// compound matrix is then within e^(-8) of rank one. The samples added make no root, the
/// equation's sign changes alone do: a lower decay costs evaluations, a higher one leaves the
/// resonances behind weaker layers to the samples.
const FACTOR_DECAY: f64 = 4.0;

/// The velocities (m/s) the count scans between, surf96's: 0.9 times the half-space Rayleigh
/// velocity of the slowest layer (a fluid layer's P velocity where that is the slowest), and
/// the fastest Vs.
fn scan_bounds(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut betmx = -1.0e20_f64;
    let mut betmn = 1.0e20_f64;
    let mut jmn = 0;
    let mut jsol = false;
    for (i, (&p, &s)) in a.iter().zip(b).enumerate() {
        if s > FLUID_SHEAR_VELOCITY_M_PER_S && s < betmn {
            (betmn, jmn, jsol) = (s, i, false);
        } else if s < FLUID_SHEAR_VELOCITY_M_PER_S && p < betmn {
            (betmn, jmn, jsol) = (p, i, true);
        }
        betmx = betmx.max(s);
    }
    (
        0.9 * if jsol { betmn } else { gtsolh(a[jmn], b[jmn]) },
        betmx,
    )
}

/// A sign change of the period equation the count found, at velocity `c`: a root, or a pole the
/// equation changes sign across; in coarse step `step` (from sample step - 1 to sample step).
#[derive(Clone, Copy)]
struct Crossing {
    c: f64,
    root: bool,
    step: usize,
}

/// The sign change between `(c1, del1)` and `(c2, del2)` (velocities, c1 < c2 <= `top`, and the
/// period equation there), refined: a root unless the equation rises toward it (`root_at`).
fn crossing(
    wave: Wave,
    omega: f64,
    m: &Model,
    (c1, del1): (f64, f64),
    (c2, del2): (f64, f64),
    top: f64,
    step: usize,
) -> Crossing {
    let c = refine(wave, omega, c1, c2, del1, del2, m);
    match root_at(wave, omega, m, c, top) {
        Some(root) => Crossing {
            c: root,
            root: true,
            step,
        },
        None => Crossing {
            c,
            root: false,
            step,
        },
    }
}

/// A sample of the count (velocity, period equation) and its factors (`Factor`).
type Sampled<'a> = ((f64, f64), &'a [Factor]);

/// A velocity, the period equation there and the roots below it (`Scan::split`).
type Counted = (f64, f64, f64);

/// The roots among `crossings`.
fn roots_among(crossings: &[Crossing]) -> usize {
    crossings.iter().filter(|x| x.root).count()
}

/// The factor of the cut at `layer` (`Factor`) at velocity `c`, NaN where the layer does not cut
/// the equation there; `probe` holds the factors.
fn factor_at(omega: f64, m: &Model, c: f64, layer: usize, probe: &mut Vec<Factor>) -> f64 {
    probe.clear();
    rayleigh(omega / c, omega, m, Some(probe));
    probe
        .iter()
        .find(|x| x.layer == layer)
        .map_or(f64::NAN, |x| x.value)
}

/// The sign changes from `low` to `high` (velocity and period equation, with its factors, none
/// for Love waves; low < high <= `top`) in coarse step `step`, into `out` by increasing velocity
/// (`crossing`). Where the same layers cut the Rayleigh-wave equation at both ends (`Factor`),
/// they cut it all along (a layer's decay falls as the velocity rises); where two factors or
/// more change sign there, each brings a root which the equation's sign at the ends need not
/// show (a buried waveguide's resonance beside another's, or beside a mode of the layers above):
/// their zeros are located on the factors, and the equation sampled between each two, its sign
/// changes then refined on it. `probe` holds factors.
#[allow(clippy::too_many_arguments)]
fn changes(
    wave: Wave,
    omega: f64,
    m: &Model,
    (top, step): (f64, usize),
    ((low, low_f), (high, high_f)): (Sampled, Sampled),
    probe: &mut Vec<Factor>,
    out: &mut Vec<Crossing>,
) {
    let flips = |(x, y): &(&Factor, &Factor)| (x.value < 0.0) != (y.value < 0.0);
    let cut =
        low_f.len() == high_f.len() && low_f.iter().zip(high_f).all(|(x, y)| x.layer == y.layer);
    let mut before = low;
    if cut && low_f.iter().zip(high_f).filter(flips).count() > 1 {
        let mut zeros: Vec<f64> = low_f
            .iter()
            .zip(high_f)
            .filter(flips)
            .map(|(x, y)| {
                let layer = x.layer;
                let at = |c: f64| factor_at(omega, m, c, layer, probe);
                regula_falsi(at, (low.0, x.value), (high.0, y.value))
            })
            .collect();
        zeros.sort_by(f64::total_cmp);
        for pair in zeros.windows(2) {
            let c = 0.5 * (pair[0] + pair[1]);
            let sample = (c, dltar(wave, omega / c, omega, m));
            if (before.1 < 0.0) != (sample.1 < 0.0) {
                out.push(crossing(wave, omega, m, before, sample, top, step));
            }
            before = sample;
        }
    }
    if (before.1 < 0.0) != (high.1 < 0.0) {
        out.push(crossing(wave, omega, m, before, high, top, step));
    }
}

/// The root at the sign change within TOLERANCE of `c` (refined there), None at a pole. A root's
/// equation falls toward zero: `c` where it falls by more than half from 8 tolerances below `c`
/// to 2. Else (a root steeper than that, a resonance overshooting before it crosses, or a mode
/// the surface barely sees: a layer's evanescent waves so strong that its scaled matrix loses a
/// rank, the equation flipping sign at about the same magnitude, the jump of a zero of the
/// determinant) the change is located to the floats' resolution (below `top`), and is the float
/// either side of it where the equation is the smaller: unless the equation is there, on both
/// floats, more than POLE times what it is 8 tolerances below. Across a pole it is about 1e10
/// times that, at a resonance's overshoot or a jump tens at most.
fn root_at(wave: Wave, omega: f64, m: &Model, c: f64, top: f64) -> Option<f64> {
    let at = |v: f64| dltar(wave, omega / v, omega, m);
    let far = |change: f64| at(change * (1.0 - 8.0 * TOLERANCE)).abs();
    if at(c * (1.0 - 2.0 * TOLERANCE)).abs() < 0.5 * far(c) {
        return Some(c);
    }
    let (mut low, mut high) = (
        c * (1.0 - 8.0 * TOLERANCE),
        (c * (1.0 + 8.0 * TOLERANCE)).min(top),
    );
    let below = at(low) < 0.0;
    if below == (at(high) < 0.0) {
        return Some(c);
    }
    // Floats 16 tolerances apart are 2^40 floats apart at most: halved 128 times, two are next
    // to each other.
    for _ in 0..128 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if (at(middle) < 0.0) == below {
            low = middle;
        } else {
            high = middle;
        }
    }
    let (at_low, at_high) = (at(low).abs(), at(high).abs());
    if at_low.min(at_high) > POLE * far(low) {
        return None;
    }
    Some(if at_low <= at_high { low } else { high })
}

/// A velocity between `a` and `b` where the period equation, of the sign `negative` says at both
/// and dipping toward zero between them, has the other sign: the dip's minimum located by a
/// golden-section search, until the equation crosses zero or the interval is TOLERANCE of `b`
/// wide (a hundred shrinks at most). None where it does not cross.
fn crossing_in_dip(
    wave: Wave,
    omega: f64,
    m: &Model,
    a: f64,
    b: f64,
    negative: bool,
) -> Option<f64> {
    const SHORT: f64 = 0.381_966_011_250_105_1; // 2 - the golden ratio
    let signed = |c: f64| {
        let del = dltar(wave, omega / c, omega, m);
        if negative { -del } else { del }
    };
    let (mut a, mut b) = (a, b);
    let (mut x1, mut x2) = (a + SHORT * (b - a), b - SHORT * (b - a));
    let (mut f1, mut f2) = (signed(x1), signed(x2));
    // The other sign, as the count's sign changes read it: a zero is on the positive side.
    let crosses = |value: f64| value < 0.0 || (negative && value == 0.0);
    for _ in 0..100 {
        if crosses(f1) {
            return Some(x1);
        }
        if crosses(f2) {
            return Some(x2);
        }
        if b - a <= TOLERANCE * b {
            return None;
        }
        if f1 < f2 {
            (b, x2, f2) = (x2, x1, f1);
            x1 = a + SHORT * (b - a);
            f1 = signed(x1);
        } else {
            (a, x1, f1) = (x1, x2, f2);
            x2 = b - SHORT * (b - a);
            f2 = signed(x2);
        }
    }
    None
}

/// The vertical phase (radians) of the layers above the half-space at velocity `c` and angular
/// frequency `omega`: each one's thickness times the vertical wavenumbers of its waves that
/// propagate at c (its S wave where c is above its Vs, and for Rayleigh waves its P wave where c
/// is above its Vp). A mode adds about π to it.
fn phase(wave: Wave, omega: f64, c: f64, m: &Model) -> f64 {
    let slowness = 1.0 / (c * c);
    let vertical = |v: f64| {
        if v > 0.0 {
            (1.0 / (v * v) - slowness).max(0.0).sqrt()
        } else {
            0.0
        }
    };
    let layers = m.d.len() - 1;
    let sum: f64 = (0..layers)
        .map(|i| {
            let p = if wave == Wave::Rayleigh {
                vertical(m.a[i])
            } else {
                0.0
            };
            m.d[i] * (vertical(m.b[i]) + p)
        })
        .sum();
    omega * sum
}

/// Whether at velocity `c` and angular frequency `omega` a layer the S wave propagates in lies
/// under layers it decays through by more than `narrow` (their vertical phase, the decay's
/// exponent): a waveguide the surface sees through them, its modes resonances about
/// e^(-2 x decay) of c wide.
fn buried_waveguide(omega: f64, c: f64, m: &Model, narrow: f64) -> bool {
    let slowness = 1.0 / (c * c);
    let mut decay = 0.0;
    for (&h, &s) in m.d.iter().zip(m.b).take(m.b.len() - 1) {
        if c <= s {
            decay += omega * h * (slowness - 1.0 / (s * s)).max(0.0).sqrt();
        } else if s > 0.0 && decay > narrow {
            return true;
        }
    }
    false
}

/// The count at one period: its samples (the velocity and the period equation there, the floor
/// first), and at each the roots below (Love waves' half-turns, `love_propagation`; the Rayleigh
/// modes, `modes_below`, NaN until asked), the layers' vertical phase and whether a waveguide
/// with narrow resonances lies there; the fine scans' samples; the sign changes found, by
/// increasing velocity; by step (from one sample to the next), whether it is flagged, has been
/// sampled again, hid roots, and was split by the roots below its ends; the dips searched, and
/// the steps a dip waits on; the half-space's velocities below the top; the floor, the top, the
/// steps (the coarse one and the fine one), the vertical phase between two samples where modes
/// crowd, the roots wanted, and the roots a split goes on to and the halvings it has left. Kept
/// from one period to the next, so as not to allocate at each.
#[derive(Default)]
struct Scan {
    samples: Vec<(f64, f64)>,
    factors: Vec<Factor>,
    factor_from: Vec<usize>,
    turns: Vec<f64>,
    phases: Vec<f64>,
    fine_samples: Vec<(f64, f64)>,
    merged: Vec<(f64, f64)>,
    crossings: Vec<Crossing>,
    fine: Vec<Crossing>,
    flagged: Vec<bool>,
    fined: Vec<bool>,
    hidden: Vec<bool>,
    parted: Vec<bool>,
    dipped: Vec<f64>,
    waiting: Vec<usize>,
    cusps: Vec<f64>,
    buried: Vec<bool>,
    before_f: Vec<Factor>,
    sample_f: Vec<Factor>,
    probe: Vec<Factor>,
    floor: f64,
    top: f64,
    dc: f64,
    fine_dc: f64,
    crowded: f64,
    want: usize,
    enough: usize,
    halvings: usize,
}

impl Scan {
    /// Counts the roots of `wave`'s period equation at angular frequency `omega` (`roots` gives
    /// them): from `floor` up (`next_sample`) until `want` are found and two samples more, or to
    /// `top`; then the flagged steps (`flag`) are sampled again on the fine grid, their sign
    /// changes replacing the step's, the pairs in the dips of the samples
    /// FINE_VELOCITY_STEP_M_PER_S or less apart are found (`pairs_in_dips`), and the steps holding
    /// more roots than found are split (`love_check`, `rayleigh_check`), until none finds more; and
    /// on again where fewer than `want` roots are then left. With `dc` no wider than
    /// FINE_VELOCITY_STEP_M_PER_S, no step is sampled again: its own samples' dips are searched. A
    /// `dc` below TOLERANCE of the top is taken as that. Bounds that are not finite, or no range,
    /// hold no root.
    fn count(
        &mut self,
        wave: Wave,
        omega: f64,
        m: &Model,
        (floor, top): (f64, f64),
        dc: f64,
        want: usize,
    ) {
        (self.floor, self.top, self.want) = (floor, top, want);
        self.crowded = match wave {
            Wave::Rayleigh => FRAC_PI_4,
            Wave::Love => FRAC_PI_8,
        };
        self.samples.clear();
        self.factors.clear();
        self.factor_from.clear();
        self.factor_from.push(0);
        self.turns.clear();
        self.fine_samples.clear();
        self.crossings.clear();
        self.phases.clear();
        self.fined.clear();
        self.hidden.clear();
        self.parted.clear();
        self.dipped.clear();
        self.buried.clear();
        let range = floor > 0.0 && floor < top && top.is_finite();
        if !range {
            return;
        }
        // The grids' steps are a tolerance of the top at least, a million of their points at most
        // to the top. The samples where modes crowd rise by a tolerance of their own velocity (a
        // root is refined to that), so geometrically: ln(top / floor) / TOLERANCE of them at most.
        let least = TOLERANCE * top;
        self.dc = dc.max(least);
        self.fine_dc = FINE_VELOCITY_STEP_M_PER_S.max(least);
        let (dc, again) = (self.dc, self.dc > self.fine_dc);
        // The half-space's velocities below the top: past them its waves no longer decay, and
        // the equation has a cusp there, roots on either side of it.
        let n = m.b.len() - 1;
        self.cusps.clear();
        self.cusps.push(m.b[n]);
        if wave == Wave::Rayleigh {
            self.cusps.push(m.a[n]);
        }
        self.cusps.retain(|&v| v < top);
        self.push(wave, omega, m, (floor, phase(wave, omega, floor, m)));
        let mut next = 1; // the coarse grid's next point: floor + next dc
        loop {
            let mut beyond = 0;
            let mut at_top =
                self.samples.len() > 1 && self.samples[self.samples.len() - 1].0 >= top;
            while !at_top {
                if self.roots().count() >= want {
                    if beyond == 2 {
                        break;
                    }
                    beyond += 1;
                }
                let coarse = (floor + next as f64 * dc).min(top);
                // A cusp is sampled: surf96 takes the half-space's waves to decay past it as
                // before it, so that the equation is about even across it, and a root just below
                // it has another just above, the sample between them.
                let last = self.samples[self.samples.len() - 1].0;
                let ceiling = self
                    .cusps
                    .iter()
                    .copied()
                    .filter(|&v| v > last)
                    .fold(coarse, f64::min);
                let sample = self.next_sample(wave, omega, m, ceiling);
                if sample.0 >= coarse {
                    next += 1;
                }
                self.push(wave, omega, m, sample);
                at_top = sample.0 >= top;
            }
            // Each pass samples a step again, finds a dip's pair or splits a step, none twice.
            loop {
                let mut changed = false;
                if again {
                    self.flag(at_top);
                    for step in 1..self.samples.len() {
                        if self.flagged[step] && !self.fined[step] {
                            self.scan_fine(wave, omega, m, step);
                            changed = true;
                        }
                    }
                }
                changed |= self.pairs_in_dips(wave, omega, m, again);
                changed |= match wave {
                    Wave::Love => self.love_check(omega, m),
                    Wave::Rayleigh => self.rayleigh_check(omega, m),
                };
                if !changed {
                    break;
                }
            }
            if at_top || self.roots().count() >= want {
                return;
            }
        }
    }

    /// The velocity of the next sample and the layers' vertical phase there (`phase`): `ceiling`
    /// at most (the coarse grid's next point, or a cusp before it), where the phase reaches its
    /// next multiple of `crowded` before it, located to TOLERANCE of it and TOLERANCE of the last
    /// sample above it at least. A mode adds about π to the phase, so that where modes crowd a step
    /// holds one.
    fn next_sample(&self, wave: Wave, omega: f64, m: &Model, ceiling: f64) -> (f64, f64) {
        let low = self.samples[self.samples.len() - 1].0;
        let level =
            ((self.phases[self.phases.len() - 1] / self.crowded).floor() + 1.0) * self.crowded;
        let at_ceiling = phase(wave, omega, ceiling, m);
        if at_ceiling.partial_cmp(&level) != Some(std::cmp::Ordering::Greater) {
            return (ceiling, at_ceiling);
        }
        // The phase grows with the velocity, so that it crosses the level once: located by
        // Illinois' regula falsi, as `refine` locates a root.
        let (mut c1, mut f1) = (low, self.phases[self.phases.len() - 1] - level);
        let (mut c2, mut f2, mut at2) = (ceiling, at_ceiling - level, at_ceiling);
        let mut side = 0_i8;
        for _ in 0..64 {
            if c2 - c1 <= TOLERANCE * c2 {
                break;
            }
            let mut c = c1 - f1 * (c2 - c1) / (f2 - f1);
            if !(c1 < c && c < c2) {
                c = 0.5 * (c1 + c2);
            }
            let at = phase(wave, omega, c, m);
            if at < level {
                (c1, f1) = (c, at - level);
                if side == -1 {
                    f2 *= 0.5;
                }
                side = -1;
            } else {
                (c2, f2, at2) = (c, at - level, at);
                if side == 1 {
                    f1 *= 0.5;
                }
                side = 1;
            }
        }
        let c = c2.max(low * (1.0 + TOLERANCE)).min(ceiling);
        (
            c,
            if c == c2 {
                at2
            } else {
                phase(wave, omega, c, m)
            },
        )
    }

    /// Adds the sample at velocity `c` (the layers' vertical phase `at` there), and the sign
    /// change from the one before.
    fn push(&mut self, wave: Wave, omega: f64, m: &Model, (c, at): (f64, f64)) {
        let from = self.factors.len();
        // The Rayleigh modes below a sample are counted when first asked (`below`).
        let (del, turns) = match wave {
            Wave::Love => love_propagation(omega / c, omega, m, true),
            Wave::Rayleigh => (
                rayleigh(omega / c, omega, m, Some(&mut self.factors)),
                f64::NAN,
            ),
        };
        self.turns.push(turns);
        if let Some(&before) = self.samples.last() {
            let step = self.samples.len();
            let below = &self.factors[self.factor_from[step - 1]..from];
            let ends = ((before, below), ((c, del), &self.factors[from..]));
            changes(
                wave,
                omega,
                m,
                (self.top, step),
                ends,
                &mut self.probe,
                &mut self.crossings,
            );
        }
        self.factor_from.push(self.factors.len());
        self.samples.push((c, del));
        self.phases.push(at);
        // Resonances narrower than a step can hide in it: e^(-2 x decay) c < dc.
        let narrow = 0.5 * (c / self.dc).ln();
        self.buried.push(buried_waveguide(omega, c, m, narrow));
        self.fined.push(false);
        self.hidden.push(false);
        self.parted.push(false);
    }

    /// The roots counted, by increasing velocity.
    fn roots(&self) -> impl Iterator<Item = f64> + '_ {
        self.crossings.iter().filter(|x| x.root).map(|x| x.c)
    }

    /// Flags the steps where roots may hide, so many sign changes in a step that they cancel:
    /// - either side of a dip, a sample where the period equation is less than at the samples
    ///   beside it (the one beside it at the floor, and at the top once reached), the three
    ///   divided by their distances to the roots within two steps, so that a pair beside a root
    ///   found shows;
    /// - at the half-space's velocities below the top, the equation's cusps;
    /// - where a waveguide lies under layers its waves decay through so much that its modes,
    ///   resonances the surface sees through them, are narrower than a step;
    /// - from a root found to the next where they lie within two steps of each other;
    /// - beside a step whose fine scan found roots its ends did not show.
    fn flag(&mut self, at_top: bool) {
        let last = self.samples.len() - 1;
        self.flagged.clear();
        self.flagged.resize(last + 1, false);
        let middles = if at_top { last } else { last - 1 };
        for j in 0..=middles {
            // The three samples deflated alike, by the roots within two steps of the middle one.
            let near = |x: &&Crossing| x.root && x.step + 1 >= j && x.step <= j + 2;
            let deflated = |i: usize| {
                let (c, del) = self.samples[i];
                self.crossings
                    .iter()
                    .filter(near)
                    .fold(del.abs(), |value, x| {
                        value / (c - x.c).abs().max(TOLERANCE * c)
                    })
            };
            let middle = deflated(j);
            let below = j == 0 || middle < deflated(j - 1);
            let above = j == last || middle < deflated(j + 1);
            if below && above {
                self.flagged[j.max(1)..=(j + 1).min(last)].fill(true);
            }
        }
        for step in 1..=last {
            let (low, high) = (self.samples[step - 1].0, self.samples[step].0);
            let cusp = self.cusps.iter().any(|&v| low <= v && v <= high);
            if cusp || self.buried[step - 1] || self.buried[step] {
                self.flagged[step] = true;
            }
        }
        let mut previous = usize::MAX;
        for x in self.crossings.iter().filter(|x| x.root) {
            if previous != usize::MAX && x.step - previous <= 2 {
                self.flagged[previous..=x.step].fill(true);
            }
            previous = x.step;
        }
        for step in 1..=last {
            if self.hidden[step] {
                for next in [step - 1, step + 1] {
                    if (1..=last).contains(&next) {
                        self.flagged[next] = true;
                    }
                }
            }
        }
    }

    /// Samples step `step` again at the fine grid's points inside it, floor + j
    /// FINE_VELOCITY_STEP_M_PER_S as the count by that step samples them, its sign changes
    /// replacing the step's; once.
    fn scan_fine(&mut self, wave: Wave, omega: f64, m: &Model, step: usize) {
        let (low, high) = (self.samples[step - 1], self.samples[step]);
        // A point a hair from the step's ends is theirs.
        let margin = 1.0e-9 * high.0;
        let mut j = ((low.0 - self.floor) / self.fine_dc).floor().max(0.0);
        let mut before = low;
        let (mut before_f, mut sample_f) = (take(&mut self.before_f), take(&mut self.sample_f));
        before_f.clear();
        before_f
            .extend_from_slice(&self.factors[self.factor_from[step - 1]..self.factor_from[step]]);
        self.fine.clear();
        loop {
            let c = self.floor + j * self.fine_dc;
            j += 1.0;
            if c <= low.0 + margin {
                continue;
            }
            let end = c >= high.0 - margin;
            sample_f.clear();
            let sample = if end {
                let ends = self.factor_from[step]..self.factor_from[step + 1];
                sample_f.extend_from_slice(&self.factors[ends]);
                high
            } else if wave == Wave::Rayleigh {
                (c, rayleigh(omega / c, omega, m, Some(&mut sample_f)))
            } else {
                (c, dltar(wave, omega / c, omega, m))
            };
            let ends = ((before, &before_f[..]), (sample, &sample_f[..]));
            changes(
                wave,
                omega,
                m,
                (self.top, step),
                ends,
                &mut self.probe,
                &mut self.fine,
            );
            if end {
                break;
            }
            self.fine_samples.push(sample);
            before = sample;
            std::mem::swap(&mut before_f, &mut sample_f);
        }
        (self.before_f, self.sample_f) = (before_f, sample_f);
        let from = self.crossings.partition_point(|x| x.step < step);
        let to = self.crossings.partition_point(|x| x.step <= step);
        self.hidden[step] = roots_among(&self.fine) > roots_among(&self.crossings[from..to]);
        self.crossings.splice(from..to, self.fine.drain(..));
        self.fined[step] = true;
    }

    /// Love waves: the roots each step below the half-space's Vs holds, by its ends' half-turns
    /// (`love_propagation`). A step holding more than the roots found in it is split (`part`).
    /// Whether a step was so split.
    fn love_check(&mut self, omega: f64, m: &Model) -> bool {
        let half_space = m.b[m.b.len() - 1];
        let mut found = false;
        for step in 1..self.samples.len() {
            if self.samples[step].0 > half_space {
                break;
            }
            let roots = self.found(step - 1, step) as f64;
            if !self.parted[step] && self.turns[step] - self.turns[step - 1] > roots {
                self.part(Wave::Love, omega, m, step);
                found = true;
            }
        }
        found
    }

    /// Rayleigh waves: the roots the samples up to the half-space's Vs hold, by the modes below
    /// them (`modes_below`). They are none or more below the floor, so that where the modes below
    /// the last sample are no more than the roots found, none is missed: one count a period.
    /// Else the steps holding more than the roots found in them are located (`locate`) and split
    /// (`part`). Whether a step was so split.
    fn rayleigh_check(&mut self, omega: f64, m: &Model) -> bool {
        let half_space = m.b[m.b.len() - 1];
        let within = self
            .samples
            .partition_point(|sample| sample.0 <= half_space);
        if within < 2 {
            return false;
        }
        let last = within - 1;
        if self.below(last, omega, m) > self.found(0, last) as f64 {
            self.locate(omega, m, 0, last)
        } else {
            false
        }
    }

    /// The Rayleigh modes below sample `i` (`modes_below`), counted when first asked; NaN where
    /// the count cannot say.
    fn below(&mut self, i: usize, omega: f64, m: &Model) -> f64 {
        if self.turns[i].is_nan() {
            self.turns[i] = modes_below(omega / self.samples[i].0, omega, m);
        }
        self.turns[i]
    }

    /// The roots found from sample `i` to sample `j`.
    fn found(&self, i: usize, j: usize) -> usize {
        let from = self.crossings.partition_point(|x| x.step <= i);
        let to = self.crossings.partition_point(|x| x.step <= j);
        roots_among(&self.crossings[from..to])
    }

    /// Splits the steps from sample `i` to sample `j` that hold more Rayleigh modes than roots
    /// found (`part`), each once: the samples halved while the modes between them are more than
    /// the roots found there. Whether a step was split.
    fn locate(&mut self, omega: f64, m: &Model, i: usize, j: usize) -> bool {
        let holds = self.below(j, omega, m) - self.below(i, omega, m);
        if holds.partial_cmp(&(self.found(i, j) as f64)) != Some(std::cmp::Ordering::Greater) {
            return false;
        }
        if j > i + 1 {
            let middle = i + (j - i) / 2;
            let lower = self.locate(omega, m, i, middle);
            return self.locate(omega, m, middle, j) || lower;
        }
        if self.parted[j] {
            return false;
        }
        self.part(Wave::Rayleigh, omega, m, j);
        true
    }

    /// Splits step `step` by the roots below its ends (`split`), once: from its slowest root up,
    /// until the split holds `enough` roots, the roots wanted and more than the step had, so that
    /// the step's slowest roots are the same whatever the roots wanted. The roots found replace
    /// the step's, which is then not sampled again: Love waves' always, Rayleigh waves' where
    /// they are more, so that a split the count misleads leaves the step as it was. The step's
    /// own roots above those found are let go: they lie past the roots wanted.
    fn part(&mut self, wave: Wave, omega: f64, m: &Model, step: usize) {
        let (low, high) = (self.samples[step - 1], self.samples[step]);
        let from = self.crossings.partition_point(|x| x.step < step);
        let to = self.crossings.partition_point(|x| x.step <= step);
        let had = roots_among(&self.crossings[from..to]);
        self.fine.clear();
        self.enough = self.want.max(had + 1);
        self.halvings = 64 * (self.enough + 1);
        let ends = (
            (low.0, low.1, self.turns[step - 1]),
            (high.0, high.1, self.turns[step]),
        );
        self.split(wave, omega, m, ends, step);
        if wave == Wave::Love || roots_among(&self.fine) > had {
            self.crossings.splice(from..to, self.fine.drain(..));
            self.hidden[step] = true;
            self.fined[step] = true;
        }
        self.parted[step] = true;
    }

    /// The roots between `low` and `high` (velocity, period equation, and the roots below: Love
    /// waves' half-turns, the Rayleigh modes), into `fine` by increasing velocity: halved until
    /// a part holds one root and the equation changes sign across it, or is TOLERANCE of its
    /// velocity wide, its roots then all there. A part that holds none is left. The Rayleigh
    /// modes also say what a sign change is: a root where one lies in its part, whatever the
    /// overshoot beside it (`root_at`); and a sign change they do not hold is kept as `root_at`
    /// judges it. A narrow part's Rayleigh roots are odd where the equation changes sign across
    /// it, even where not. It ends once it holds `enough` roots (`part`), and after 64 halvings
    /// for each of those and 64 more.
    fn split(
        &mut self,
        wave: Wave,
        omega: f64,
        m: &Model,
        (low, high): (Counted, Counted),
        step: usize,
    ) {
        // Where the count cannot say, the sign change alone does.
        let holds = Some(high.2 - low.2)
            .filter(|x| x.is_finite())
            .unwrap_or(0.0);
        let changes = (low.1 < 0.0) != (high.1 < 0.0);
        let shows = wave == Wave::Rayleigh && changes;
        if !(holds >= 1.0 || shows) || roots_among(&self.fine) >= self.enough {
            return;
        }
        let narrow = high.0 - low.0 <= TOLERANCE * high.0;
        if narrow || (changes && holds <= 1.0) {
            let mut x = Crossing {
                c: 0.5 * (low.0 + high.0),
                root: true,
                step,
            };
            if changes {
                let ends = ((low.0, low.1), (high.0, high.1));
                x = crossing(wave, omega, m, ends.0, ends.1, self.top, step);
            }
            // The roots below say a root lies there: a narrow part's, and a Rayleigh sign change
            // whatever the overshoot beside it, which `root_at` may take for a pole's.
            x.root |= holds >= 1.0 && (narrow || wave == Wave::Rayleigh);
            // Roots closer than the tolerance, the count of them (the roots it goes on to at most).
            let roots = match wave {
                _ if !narrow => 1.0,
                Wave::Love => holds,
                Wave::Rayleigh if changes => 2.0 * (0.5 * (holds - 1.0)).floor().max(0.0) + 1.0,
                Wave::Rayleigh => 2.0 * (0.5 * holds).floor(),
            };
            let roots = roots.min(self.enough as f64) as usize;
            self.fine.extend(std::iter::repeat_n(x, roots));
            return;
        }
        if self.halvings == 0 {
            return;
        }
        self.halvings -= 1;
        let c = 0.5 * (low.0 + high.0);
        let middle = match wave {
            Wave::Love => {
                let (del, turns) = love_propagation(omega / c, omega, m, true);
                (c, del, turns)
            }
            // The middle, or where the count cannot say there, a point beside it.
            Wave::Rayleigh => {
                let aside = 0.125 * (high.0 - low.0);
                let (c, modes) = [c, c - aside, c + aside]
                    .into_iter()
                    .map(|c| (c, modes_below(omega / c, omega, m)))
                    .find(|(_, modes)| modes.is_finite())
                    .unwrap_or((c, f64::NAN));
                (c, dltar4(omega / c, omega, m), modes)
            }
        };
        self.split(wave, omega, m, (low, middle), step);
        self.split(wave, omega, m, (middle, high), step);
    }

    /// Finds the pairs of roots the dips of the samples FINE_VELOCITY_STEP_M_PER_S or less apart
    /// may hold (a sample of the same sign as the two beside it and less than both in magnitude).
    /// With `again`, a dip whose steps have not been sampled again waits for them to be (here, the
    /// dip then searched on their samples): the samples of a dip searched are kept. Each dip's
    /// minimum is located (`crossing_in_dip`), and where the equation crosses zero there the two
    /// roots it brackets are counted, their step said to have hidden roots. A dip is searched once.
    /// Whether a pair was found or a step sampled again.
    fn pairs_in_dips(&mut self, wave: Wave, omega: f64, m: &Model, again: bool) -> bool {
        self.merged.clear();
        self.merged.extend_from_slice(&self.samples);
        self.merged.extend_from_slice(&self.fine_samples);
        self.merged.sort_by(|x, y| x.0.total_cmp(&y.0));
        let close = self.fine_dc * (1.0 + 1.0e-6);
        let last = self.samples.len() - 1;
        let mut found = false;
        self.waiting.clear();
        for i in 1..self.merged.len().saturating_sub(1) {
            let (p, q, r) = (self.merged[i - 1], self.merged[i], self.merged[i + 1]);
            let negative = q.1 < 0.0;
            let dip = q.0 - p.0 <= close
                && r.0 - q.0 <= close
                && (p.1 < 0.0) == negative
                && (r.1 < 0.0) == negative
                && q.1.abs() < p.1.abs()
                && q.1.abs() < r.1.abs();
            if !dip || self.dipped.contains(&q.0) {
                continue;
            }
            // The steps from p to q and from q to r.
            let steps = [0.5 * (p.0 + q.0), 0.5 * (q.0 + r.0)]
                .map(|c| self.samples.partition_point(|s| s.0 < c).clamp(1, last));
            if again && steps.iter().any(|&step| !self.fined[step]) {
                self.waiting.extend(steps);
                continue;
            }
            self.dipped.push(q.0);
            let Some(c) = crossing_in_dip(wave, omega, m, p.0, r.0, negative) else {
                continue;
            };
            let middle = (c, dltar(wave, omega / c, omega, m));
            let pair = [(p, middle), (middle, r)].map(|(low, high)| {
                let mut x = crossing(wave, omega, m, low, high, self.top, 0);
                x.step = self.samples.partition_point(|s| s.0 < x.c).clamp(1, last);
                x
            });
            // A root a Love wave's split found already is not counted twice.
            let counted = |x: &Crossing| {
                let at = self.crossings.partition_point(|y| y.c < x.c);
                self.crossings[at.saturating_sub(1)..(at + 1).min(self.crossings.len())]
                    .iter()
                    .any(|y| (y.c - x.c).abs() <= 2.0 * TOLERANCE * x.c)
            };
            let new = pair.map(|x| (!counted(&x)).then_some(x));
            for x in new.into_iter().flatten() {
                let at = self.crossings.partition_point(|y| y.c < x.c);
                self.crossings.insert(at, x);
                self.hidden[x.step] = true;
            }
            found = true;
        }
        for k in 0..self.waiting.len() {
            let step = self.waiting[k];
            if !self.fined[step] {
                self.scan_fine(wave, omega, m, step);
                found = true;
            }
        }
        found
    }
}

/// The phase velocities (m/s) of `wave`'s modes 0 to `max_mode` (0: the fundamental), a row each,
/// at the periods `t` (s, positive, in any order) of the layers' thicknesses `d` (m, the last one's
/// ignored: a half-space), P- and S-wave velocities `a` and `b` (m/s) and densities `rho` (kg/m³),
/// top down; 0 where a mode does not exist at a period. Each period is searched on its own, so a
/// velocity is the same whichever periods are asked with it: the period equation's roots counted up
/// from surf96's floor to its top (`scan_bounds`) by steps of `dc` (m/s, > 0; below TOLERANCE of
/// the top, taken as that), closer where modes crowd, and of FINE_VELOCITY_STEP_M_PER_S where roots
/// may hide (`Scan::count`), root n being mode n. Where a mode's branch folds back, both roots of
/// the pair are counted (one of negative group velocity), which a count of the modes below a
/// velocity alone would not see.
#[allow(clippy::too_many_arguments)]
pub fn mode_curves(
    t: &[f64],
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    max_mode: usize,
    wave: Wave,
    dc: f64,
) -> Vec<Vec<f64>> {
    mode_curves_on(1, t, d, a, b, rho, max_mode, wave, dc)
}

/// `mode_curves` on `threads` threads (1 or more; no more than the periods are used), the
/// periods dealt to them in turn: each period is searched on its own, so the curves are the
/// same bits whatever the threads.
#[allow(clippy::too_many_arguments)]
pub fn mode_curves_on(
    threads: usize,
    t: &[f64],
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    max_mode: usize,
    wave: Wave,
    dc: f64,
) -> Vec<Vec<f64>> {
    assert!(dc > 0.0, "the count's step must be > 0 m/s, got {dc}");
    let m = Model::new(d, a, b, rho);
    let bounds = scan_bounds(a, b);
    let want = max_mode + 1;
    let roots = dealt_on(threads, t.len(), |scan: &mut Scan, k| {
        scan.count(wave, TWO_PI / t[k], &m, bounds, dc, want);
        scan.roots().take(want).collect::<Vec<f64>>()
    });
    let mut curves = vec![vec![0.0; t.len()]; want];
    for (k, found) in roots.into_iter().enumerate() {
        for (curve, root) in curves.iter_mut().zip(found) {
            curve[k] = root;
        }
    }
    curves
}

/// `work` done for each of `count` items on `threads` threads (1 or more; no more than the items
/// are used), the items dealt to them in turn, each thread with its own `S` (`work`'s state from
/// one item to its next): the items' results in their order, the same whatever the threads where
/// an item's result does not depend on the state's history.
pub(crate) fn dealt_on<S: Default, T: Send>(
    threads: usize,
    count: usize,
    work: impl Fn(&mut S, usize) -> T + Sync,
) -> Vec<T> {
    let threads = threads.clamp(1, count.max(1));
    let dealt = |first: usize| -> Vec<(usize, T)> {
        let mut state = S::default();
        (first..count)
            .step_by(threads)
            .map(|k| (k, work(&mut state, k)))
            .collect()
    };
    let mut parts: Vec<(usize, T)> = if threads == 1 {
        dealt(0)
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|first| scope.spawn(move || dealt(first)))
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("an item's work panicked"))
                .collect()
        })
    };
    parts.sort_unstable_by_key(|(k, _)| *k);
    parts.into_iter().map(|(_, result)| result).collect()
}

/// The root of `wave`'s period equation at `omega` that the count's `c` stands for (within
/// TOLERANCE of it), bisected on the equation's sign until no float lies between its bounds: at a
/// root within TOLERANCE, a mode that barely moves the surface (held in a soft layer below a stiff
/// one) has its eigenfunctions, scaled to the surface, off by up to a quarter, and a velocity's
/// change for a layer's change of a few percent, a sensitivity kernel, off by as much. `c` where
/// the equation keeps its sign across c ± 2 TOLERANCE, or that span reaches the half-space's S
/// wave.
pub(crate) fn refined(wave: Wave, omega: f64, c: f64, m: &Model) -> f64 {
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

/// `curves` (m/s, `mode_curves`' at the periods `t`, a row a mode) with each root refined
/// (`refined`) on the layered model as `mode_curves` takes it; 0 where a mode does not exist.
#[allow(clippy::too_many_arguments)]
pub fn refined_curves(
    mut curves: Vec<Vec<f64>>,
    t: &[f64],
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    wave: Wave,
) -> Vec<Vec<f64>> {
    let m = Model::new(d, a, b, rho);
    for curve in &mut curves {
        for (c, &period) in curve.iter_mut().zip(t) {
            if *c > 0.0 {
                *c = refined(wave, TWO_PI / period, *c, &m);
            }
        }
    }
    curves
}

/// The phase velocities (m/s) of `wave`'s modes 0 to `max_mode`, a row each, at the periods `t`
/// (s, increasing) of the layered model as `mode_curves` takes it, 0 where a mode does not
/// exist at a period: the samplers' forward model. Each root located by the modes below a
/// velocity (`Isolated`), from the roots at the period before; where that count cannot vouch for
/// every root wanted, the period scanned as `mode_curves` scans it (by steps of `dc`, m/s).
/// Below the half-space's Vs, the count's but where a Rayleigh mode's branch folds back among the
/// roots wanted: two roots of one branch, one of negative group velocity, cancel in that count,
/// so such a pair can be skipped, mode 0 too (a high Vp/Vs and a deep Vs drop together); Love
/// waves have no such branch. At or above a slower half-space's Vs a higher mode may differ from
/// the count's, either search missing a pair closer than its step there. Panics where the periods
/// do not increase.
#[allow(clippy::too_many_arguments)]
pub fn located_curves(
    t: &[f64],
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    max_mode: usize,
    wave: Wave,
    dc: f64,
) -> Vec<Vec<f64>> {
    assert!(dc > 0.0, "the count's step must be > 0 m/s, got {dc}");
    assert!(
        t.windows(2).all(|pair| pair[0] <= pair[1]),
        "the periods must increase"
    );
    let m = Model::new(d, a, b, rho);
    let bounds = scan_bounds(a, b);
    let want = max_mode + 1;
    let mut curves = vec![vec![0.0; t.len()]; want];
    let mut scan = Scan::default();
    let mut isolated = Isolated::default();
    let top = bounds.1;
    for (k, &period) in t.iter().enumerate() {
        let omega = TWO_PI / period;
        match isolated.count(wave, omega, &m, bounds, want) {
            Located::All => {}
            Located::Above(from) => {
                // The roots wanted past those located are scanned for, from above them up.
                let more = want - isolated.roots.len();
                scan.count(wave, omega, &m, (from, top), dc, more);
                isolated.roots.extend(scan.roots());
            }
            Located::Not => {
                scan.count(wave, omega, &m, bounds, dc, want);
                isolated.roots.clear();
                isolated.roots.extend(scan.roots());
            }
        }
        for (curve, &root) in curves.iter_mut().zip(&isolated.roots) {
            curve[k] = root;
        }
        std::mem::swap(&mut isolated.earlier, &mut isolated.before);
        std::mem::swap(&mut isolated.roots, &mut isolated.before);
    }
    curves
}

/// What `Isolated::count` located: every root wanted; the roots wanted below a velocity, the
/// others to be scanned for from it up (a mode the period before did not have, or had past the
/// half-space's Vs, where the count stops); or not enough to vouch for, the whole period to be
/// scanned.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Located {
    All,
    Above(f64),
    Not,
}

/// The relative half-width of the first bracket about a root at the period before, widened
/// fourfold to WIDEST at most: so close to the root that the modes below a velocity, which do
/// not see two roots one of whose group velocities is negative, vouch for it alone.
const BRACKET: f64 = 1.0e-3;
const WIDEST: f64 = 0.256;

/// The roots of a period located by the modes below a velocity (`modes_below_of`): each between
/// two velocities whose counts differ by that root alone, within WIDEST of the root at the period
/// before, then refined. Kept from one period to the next, so as not to allocate at
/// each, and to hold the roots there (`before`).
#[derive(Default)]
struct Isolated {
    points: Vec<(f64, f64)>, // velocities, and the modes below each, by velocity
    roots: Vec<f64>,
    before: Vec<f64>,
    earlier: Vec<f64>, // the roots two periods before
}

impl Isolated {
    /// `wave`'s roots 0 to `want` - 1 at angular frequency `omega` into `roots`, each within
    /// WIDEST of the root at the period before (`Located`), mode 0 at the first period between
    /// the search's floor and the half-space's Vs. A mode the period before did not have, or had
    /// past the half-space's Vs, is scanned for above those located: the count, which two roots
    /// one of negative group velocity leave as it was, cannot say that none is there. Where a
    /// root moved further, the count cannot say, falls (such a root) or holds roots closer than
    /// TOLERANCE, or where the period equation does not change sign across a root the count
    /// holds alone, the period is scanned above the roots located, the whole period for mode 0.
    fn count(
        &mut self,
        wave: Wave,
        omega: f64,
        m: &Model,
        (floor, top): (f64, f64),
        want: usize,
    ) -> Located {
        let half_space = m.b[m.b.len() - 1];
        self.points.clear();
        self.roots.clear();
        if !(floor > 0.0 && floor < half_space && half_space <= top) {
            return Located::Not;
        }
        let mut from = floor; // every root below it located
        for n in 0..want {
            let hint = match self.before.get(n) {
                Some(&root) if root < half_space => match self.earlier.get(n) {
                    // Extrapolated from the root two periods before, with how far it moved.
                    Some(&earlier) if earlier > 0.0 => {
                        Some((2.0 * root - earlier, (root - earlier).abs() / root))
                    }
                    _ => Some((root, 0.0)),
                },
                Some(_) if n > 0 => return Located::Above(from), // past the half-space's Vs
                None if n > 0 => return Located::Above(from),    // not there the period before
                _ => None,
            };
            // Where root n is not located, mode 0 is scanned for over the whole period, a
            // higher mode above the roots located: their order is the same as the scan's.
            let unlocated = if n == 0 {
                Located::Not
            } else {
                Located::Above(from)
            };
            let Some((low, high)) = self.bracket(wave, n, hint, omega, m, from, half_space) else {
                return unlocated;
            };
            let (del1, del2) = (
                dltar(wave, omega / low, omega, m),
                dltar(wave, omega / high, omega, m),
            );
            if sign(del1) == sign(del2) {
                return unlocated;
            }
            self.roots
                .push(refine(wave, omega, low, high, del1, del2, m));
            from = high;
        }
        Located::All
    }

    /// Two velocities between which root `n` lies alone (their modes below `n` and `n` + 1),
    /// from `from` (where `n` modes lie below, the roots before located) up to the half-space's
    /// Vs, counted about `hint` (root `n` extrapolated from the periods before, and how much of
    /// it it moved: BRACKET of it, or half that, widened fourfold), then halved. A higher mode's
    /// within WIDEST of the hint. Mode 0's bracket, however wide (without a hint, from `from` to
    /// the half-space's Vs), is halved until no wider than WIDEST of its top, closing in on the
    /// slowest velocity with no mode below it but its own: mode 0, but where mode 0's own branch
    /// folds back, the modes below a velocity being 0 again between its second and third roots,
    /// where the halving may close in on the third. None where none are so, or where the count
    /// cannot say, falls, or holds roots closer than TOLERANCE.
    #[allow(clippy::too_many_arguments)]
    fn bracket(
        &mut self,
        wave: Wave,
        n: usize,
        hint: Option<(f64, f64)>,
        omega: f64,
        m: &Model,
        from: f64,
        half_space: f64,
    ) -> Option<(f64, f64)> {
        let target = n as f64;
        self.points.clear();
        self.points.push((from, target));
        let widest = if n == 0 { f64::INFINITY } else { WIDEST };
        let mut ends = [(from, target), (half_space, f64::NAN)];
        if let Some((root, moved)) = hint {
            for (end, below) in ends.iter_mut().zip([true, false]) {
                let mut width = BRACKET.max(0.5 * moved);
                *end = loop {
                    let wanted = root * if below { 1.0 - width } else { 1.0 + width };
                    let c = wanted.clamp(from, half_space);
                    if width > widest {
                        return None;
                    }
                    let count = if c == from {
                        target
                    } else {
                        self.probe(wave, c, omega, m)?
                    };
                    if (below && count <= target) || (!below && count > target) {
                        break (c, count);
                    }
                    if c != wanted {
                        return None; // the search's floor, or the half-space's Vs, reached
                    }
                    width *= 4.0;
                };
            }
        } else {
            ends[1].1 = self.probe(wave, half_space, omega, m)?;
            if ends[1].1 <= target {
                return None;
            }
        }
        let [mut low, mut high] = ends;
        while !(low.1 == target && high.1 == target + 1.0)
            || (n == 0 && high.0 - low.0 > WIDEST * high.0)
        {
            if high.0 - low.0 <= TOLERANCE * high.0 {
                return None;
            }
            let middle = 0.5 * (low.0 + high.0);
            let count = self.probe(wave, middle, omega, m)?;
            if count <= target {
                low = (middle, count);
            } else {
                high = (middle, count);
            }
        }
        Some((low.0, high.0))
    }

    /// `wave`'s modes below `c`, put in `points`; None where the count cannot say, or where it
    /// falls as the velocity rises.
    fn probe(&mut self, wave: Wave, c: f64, omega: f64, m: &Model) -> Option<f64> {
        let count = modes_below_of(wave, omega / c, omega, m);
        let at = self.points.partition_point(|p| p.0 < c);
        let rising = (at == 0 || self.points[at - 1].1 <= count)
            && (at == self.points.len() || count <= self.points[at].1);
        if !count.is_finite() || !rising {
            return None;
        }
        self.points.insert(at, (c, count));
        Some(count)
    }
}

/// How far apart, as a share of a period, the two periods a group velocity is computed from lie
/// about it: t / (1 + GROUP_PERIOD_FRACTION) and t / (1 - GROUP_PERIOD_FRACTION), as surf96 has
/// them.
pub const GROUP_PERIOD_FRACTION: f64 = 0.025;

/// The group velocities (m/s) at the periods `t` (s) of the modes whose phase velocities
/// `phase` gives at any periods (a row a mode, 0 where a mode does not exist), as surf96 computes
/// them: U = (1/t1 - 1/t2) / ((1/t1)/c1 - (1/t2)/c2), c1 and c2 the phase velocities at
/// t1 = t / (1 + GROUP_PERIOD_FRACTION) and t2 = t / (1 - GROUP_PERIOD_FRACTION); 0 where either is
/// missing. Both shifted axes keep `t`'s order.
pub fn group_velocities(t: &[f64], phase: impl Fn(&[f64]) -> Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let shorter: Vec<f64> = t
        .iter()
        .map(|&p| p / (1.0 + GROUP_PERIOD_FRACTION))
        .collect();
    let longer: Vec<f64> = t
        .iter()
        .map(|&p| p / (1.0 - GROUP_PERIOD_FRACTION))
        .collect();
    let (at_shorter, at_longer) = (phase(&shorter), phase(&longer));
    at_shorter
        .iter()
        .zip(&at_longer)
        .map(|(row1, row2)| {
            (0..t.len())
                .map(|k| {
                    let (c1, c2) = (row1[k], row2[k]);
                    if c1 > 0.0 && c2 > 0.0 {
                        let (f1, f2) = (1.0 / shorter[k], 1.0 / longer[k]);
                        (f1 - f2) / (f1 / c1 - f2 / c2)
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect()
}

/// The velocities of `velocity_type` at the periods `t` (s): `phase`'s (m/s, a row a mode, 0
/// where a mode does not exist, at any periods asked), or the group velocities computed from them
/// (`group_velocities`).
pub fn velocities_of(
    velocity_type: VelocityType,
    t: &[f64],
    phase: impl Fn(&[f64]) -> Vec<Vec<f64>>,
) -> Vec<Vec<f64>> {
    match velocity_type {
        VelocityType::Phase => phase(t),
        VelocityType::Group => group_velocities(t, phase),
    }
}

/// `wave`'s period equation at phase velocity `c` (m/s) and period `t` (s): a check of the
/// roots found.
pub fn period_equation(
    wave: Wave,
    t: f64,
    c: f64,
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
) -> f64 {
    let omega = TWO_PI / t;
    dltar(wave, omega / c, omega, &Model::new(d, a, b, rho))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers over a half-space (m, m/s, kg/m³): Vp 1.77 Vs, the densities (0.32 Vp + 770
    /// kg/m³) the tests' cases were found on.
    fn layered() -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let d = [3.0, 6.0, 1_000.0];
        let b = [180.0, 320.0, 550.0];
        let a = b.map(|v| v * 1.77);
        let rho = a.map(|v| 0.32 * v + 770.0);
        (d, a, b, rho)
    }

    #[test]
    fn a_poisson_half_space_has_its_rayleigh_wave_at_every_period() {
        // Vp = sqrt(3) Vs: the Rayleigh wave at sqrt(2 - 2 / sqrt(3)) of Vs.
        let vs = 300.0;
        let periods: Vec<f64> = (1..=30).map(|k| 1.0 / (80.0 - 2.5 * k as f64)).collect();
        let (d, a, b, rho) = ([1_000.0], [3.0_f64.sqrt() * vs], [vs], [2_000.0]);
        let c = located_curves(&periods, &d, &a, &b, &rho, 0, Wave::Rayleigh, 5.0).remove(0);
        let expected = (2.0 - 2.0 / 3.0_f64.sqrt()).sqrt() * vs;
        for value in c {
            assert!(
                (value - expected).abs() <= 2.0 * TOLERANCE * expected,
                "{value} {expected}"
            );
        }
    }

    #[test]
    fn every_velocity_found_is_a_root() {
        let (d, a, b, rho) = layered();
        let periods: Vec<f64> = (0..20).map(|k| 1.0 / (60.0 - 2.0 * k as f64)).collect();
        for wave in [Wave::Rayleigh, Wave::Love] {
            for mode in 0..2 {
                let c = mode_curves(&periods, &d, &a, &b, &rho, mode, wave, 5.0).remove(mode);
                for (&t, &v) in periods.iter().zip(&c) {
                    if v > 0.0 {
                        let below =
                            period_equation(wave, t, v * (1.0 - 4.0 * TOLERANCE), &d, &a, &b, &rho);
                        let above =
                            period_equation(wave, t, v * (1.0 + 4.0 * TOLERANCE), &d, &a, &b, &rho);
                        assert!(
                            sign(below) != sign(above),
                            "{wave:?} mode {mode} at {t} s: {v}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn love_waves_lie_between_the_top_layer_and_the_half_space() {
        // A soft layer over a stiff half-space: the fundamental Love mode starts near the
        // layer's Vs at short periods and rises toward the half-space's at long ones.
        let (d, a, b, rho) = (
            [5.0, 1_000.0],
            [354.0, 885.0],
            [200.0, 500.0],
            [1_880.0, 2_100.0],
        );
        let periods: Vec<f64> = (0..25).map(|k| 1.0 / (60.0 - 2.2 * k as f64)).collect();
        let c = mode_curves(&periods, &d, &a, &b, &rho, 0, Wave::Love, 5.0).remove(0);
        assert!(c.iter().all(|&v| v > 200.0 && v < 500.0), "{c:?}");
        assert!(c.windows(2).all(|pair| pair[1] >= pair[0]), "{c:?}");
    }

    /// Layers of Vs `b` (m/s), Vp twice as much, the densities as in `layered`.
    fn of_vs<const N: usize>(d: [f64; N], b: [f64; N]) -> [[f64; N]; 4] {
        let a = b.map(|v| v * 2.0);
        let rho = a.map(|v| 0.32 * v + 770.0);
        [d, a, b, rho]
    }

    /// A stiff crust over soft soil: Vs 500 m/s (1 m) over 150 (4 m) over a half-space of 600.
    fn stiff_crust() -> [[f64; 3]; 4] {
        of_vs([1.0, 4.0, 1_000.0], [500.0, 150.0, 600.0])
    }

    /// Grounds whose layers stiffen steeply with depth (Vs 1.8 to 3 times the layer's above, Vp
    /// 1.8 to 3.5 times Vs), three or four layers of 1 to 7 m over a half-space, drawn by a linear
    /// congruential generator: where a mode's branch folds back, a root of negative group
    /// velocity and its neighbour cancel in the modes below a velocity.
    fn steep_grounds(count: usize) -> Vec<[Vec<f64>; 4]> {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        (0..count)
            .map(|_| {
                let layers = 3 + (uniform() * 2.0) as usize;
                let mut vs = 100.0 + 100.0 * uniform();
                let mut ground: [Vec<f64>; 4] = Default::default();
                for layer in 0..=layers {
                    let vp = vs * (1.8 + 1.7 * uniform());
                    let thickness = if layer == layers {
                        1_000.0
                    } else {
                        1.0 + 6.0 * uniform()
                    };
                    ground[0].push(thickness);
                    ground[1].push(vp);
                    ground[2].push(vs);
                    ground[3].push(0.32 * vp + 770.0);
                    vs *= 1.8 + 1.2 * uniform();
                }
                ground
            })
            .collect()
    }

    /// Models as the samplers propose them, drawn by a linear congruential generator: 2 to 8
    /// layers, interfaces from 0.5 to 50 m, Vs from 80 to 2,500 m/s, each layer at least 0.8 of
    /// the one above, Vp 1.77 times Vs (the seismic inversion's ratio) and every layer's density
    /// the same (EQUAL_DENSITY_KG_PER_M3), as the samplers take them.
    fn sampler_stacks(count: usize) -> Vec<[Vec<f64>; 4]> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        (0..count)
            .map(|_| {
                let layers = 2 + (uniform() * 7.0) as usize;
                let mut depths: Vec<f64> = (1..layers).map(|_| 0.5 + 49.5 * uniform()).collect();
                depths.sort_by(f64::total_cmp);
                let mut ground: [Vec<f64>; 4] = Default::default();
                let mut vs = 80.0 + 520.0 * uniform();
                let mut top = 0.0;
                for bottom in depths.iter().copied().map(Some).chain([None]) {
                    let thickness = bottom.map_or(1_000.0, |z| z - top);
                    top = bottom.unwrap_or(top);
                    let vp = 1.77 * vs;
                    ground[0].push(thickness);
                    ground[1].push(vp);
                    ground[2].push(vs);
                    ground[3].push(crate::data::EQUAL_DENSITY_KG_PER_M3);
                    vs = (vs * (0.8 + 1.7 * uniform())).clamp(80.0, 2_500.0);
                }
                ground
            })
            .collect()
    }

    #[test]
    fn a_located_root_takes_a_few_evaluations_where_the_period_before_has_it() {
        // The samplers' setting, 30 periods log-spaced by increasing period: past the first
        // period, a few counts and a refinement for a root the period before had, where a scan
        // takes hundreds. Mode 0 alone from 60 to 5 Hz, then modes 0 and 1 from 60 to 25 Hz,
        // where the grounds have mode 1; Rayleigh and Love waves. The Love waves' equation,
        // normalized as surf96 has it, is 1 or -1 but within about a tolerance of a root, so that
        // its refinement halves the bracket (Rayleigh waves' converges in a few secants): a few
        // more evaluations a root, each a 2 x 2 propagation, a fraction of a Rayleigh one.
        fn evaluations(
            periods: &[f64],
            ground: &[[f64; 3]; 4],
            max_mode: usize,
            wave: Wave,
        ) -> (usize, usize) {
            let [d, a, b, rho] = ground;
            let before = EVALUATIONS.with(std::cell::Cell::get);
            let curves = located_curves(periods, d, a, b, rho, max_mode, wave, 5.0);
            let roots = curves.iter().flatten().filter(|&&v| v > 0.0).count();
            (EVALUATIONS.with(std::cell::Cell::get) - before, roots)
        }
        let band = |low: f64, high: f64| -> Vec<f64> {
            (0..30)
                .map(|k| 1.0 / (high * (low / high).powf(k as f64 / 29.0)))
                .collect()
        };
        let (d, a, b, rho) = layered();
        let grounds = [
            [d, a, b, rho],
            stiff_crust(),
            of_vs([4.0, 8.0, 1_000.0], [200.0, 350.0, 600.0]),
        ];
        for wave in [Wave::Rayleigh, Wave::Love] {
            for (max_mode, periods) in [(0, band(5.0, 60.0)), (1, band(25.0, 60.0))] {
                for (g, ground) in grounds.iter().enumerate() {
                    let (first, _) = evaluations(&periods[..1], ground, max_mode, wave);
                    let (used, roots) = evaluations(&periods, ground, max_mode, wave);
                    let wanted = (max_mode + 1) * periods.len();
                    let what = format!("{wave:?} waves on ground {g}, modes 0 to {max_mode}");
                    assert_eq!(roots, wanted, "{what}: every mode at every period");
                    let per_root = if wave == Wave::Love { 16 } else { 12 };
                    let budget = first + per_root * (roots - max_mode - 1);
                    assert!(
                        used <= budget,
                        "{what}: {used} evaluations, {budget} at most"
                    );
                }
            }
        }
    }

    #[test]
    fn located_roots_are_the_scans_where_vp_follows_vs() {
        // The samplers' setting, 30 periods log-spaced from 5 to 60 Hz by increasing period: the
        // roots `located_curves` locates from the period before are the scan's, modes 0 to 2,
        // below the half-space's Vs, missing where the scan's are. At or above a slower
        // half-space's Vs either search can miss a pair closer than its step.
        let periods: Vec<f64> = (0..30)
            .map(|k| 1.0 / (60.0 * (5.0_f64 / 60.0).powf(k as f64 / 29.0)))
            .collect();
        for (g, [d, a, b, rho]) in sampler_stacks(200).into_iter().enumerate() {
            let scanned = mode_curves(&periods, &d, &a, &b, &rho, 2, Wave::Rayleigh, 5.0);
            let located = located_curves(&periods, &d, &a, &b, &rho, 2, Wave::Rayleigh, 5.0);
            let top = 0.9999 * b[b.len() - 1];
            for (mode, (found, expected)) in located.iter().zip(&scanned).enumerate() {
                for (k, (&u, &v)) in found.iter().zip(expected).enumerate() {
                    assert!(
                        u >= top || v >= top || (u - v).abs() <= 2.0 * TOLERANCE * v,
                        "stack {g}: mode {mode} at period {k}: {u} against {v}"
                    );
                }
            }
        }
    }

    /// The grounds Love waves are located on: `layered`'s, the stiff crust's, and a soft layer's
    /// (Vs 300 over 150 over a half-space of 450 m/s, 3 and 4 m).
    fn love_grounds() -> Vec<[Vec<f64>; 4]> {
        let (d, a, b, rho) = layered();
        [
            [d, a, b, rho],
            stiff_crust(),
            of_vs([3.0, 4.0, 1_000.0], [300.0, 150.0, 450.0]),
        ]
        .into_iter()
        .map(|ground| ground.map(|column| column.to_vec()))
        .collect()
    }

    #[test]
    fn the_love_modes_below_a_velocity_are_the_roots_below_it() {
        // From the search's floor to the half-space's Vs, the half-turns of the Love waves'
        // propagation are the roots below a velocity: none below mode 0, n between modes n - 1
        // and n, as the count finds them, at 60, 20 and 5 Hz.
        for (g, [d, a, b, rho]) in love_grounds().iter().enumerate() {
            let m = Model::new(d, a, b, rho);
            let (floor, _) = scan_bounds(a, b);
            for t in [1.0 / 60.0, 1.0 / 20.0, 1.0 / 5.0] {
                let omega = TWO_PI / t;
                let curves = mode_curves(&[t], d, a, b, rho, 5, Wave::Love, 5.0);
                let mut edges = vec![floor];
                edges.extend(curves.iter().map(|curve| curve[0]).filter(|&c| c > 0.0));
                edges.push(b[b.len() - 1]);
                for (n, pair) in edges.windows(2).enumerate() {
                    let c = 0.5 * (pair[0] + pair[1]);
                    let below = modes_below_of(Wave::Love, omega / c, omega, &m);
                    assert_eq!(below, n as f64, "ground {g} at {t} s: {c} m/s, {edges:?}");
                }
            }
        }
    }

    #[test]
    fn love_roots_located_are_the_counts() {
        // The samplers' periods, 30 log-spaced from 5 to 60 Hz by increasing period: the Love
        // roots located from the period before are the count's, modes 0 to 2, mode 0 at each.
        let periods: Vec<f64> = (0..30)
            .map(|k| 1.0 / (60.0 * (5.0_f64 / 60.0).powf(k as f64 / 29.0)))
            .collect();
        for (g, [d, a, b, rho]) in love_grounds().iter().enumerate() {
            let counted = mode_curves(&periods, d, a, b, rho, 2, Wave::Love, 5.0);
            let located = located_curves(&periods, d, a, b, rho, 2, Wave::Love, 5.0);
            assert!(
                counted[0].iter().all(|&c| c > 0.0),
                "ground {g}: {counted:?}"
            );
            assert_same_modes(&located, &counted, &format!("ground {g}"));
        }
    }

    #[test]
    fn the_group_formula_is_surf96s() {
        // Phase velocities of 200 m/s at 0.1 / 1.025 s and 210 m/s at 0.1 / 0.975 s: surf96's
        // group velocity at 0.1 s, (1/t1 - 1/t2) / (1/(t1 c1) - 1/(t2 c2)), 0.5 / (10.25 / 200 -
        // 9.75 / 210) = 14,000 / 135 m/s; none where either phase velocity is missing.
        let phase = |c2: f64| {
            move |t: &[f64]| {
                vec![
                    t.iter()
                        .map(|&p| if p < 0.1 { 200.0 } else { c2 })
                        .collect(),
                ]
            }
        };
        let group = group_velocities(&[0.1], phase(210.0));
        assert!(
            (group[0][0] - 14_000.0 / 135.0).abs() <= 1.0e-9,
            "{group:?}"
        );
        assert_eq!(group_velocities(&[0.1], phase(0.0)), vec![vec![0.0]]);
    }

    #[test]
    fn a_half_space_group_velocity_is_its_phase_velocity() {
        // A Poisson half-space's Rayleigh wave does not disperse: its group velocity is its phase
        // velocity, within what the formula makes of the roots' tolerance (each phase velocity's
        // error over the periods' 5 % apart), counted or located alike.
        let vs = 300.0;
        let periods: Vec<f64> = (1..=30).map(|k| 1.0 / (80.0 - 2.5 * k as f64)).collect();
        let (d, a, b, rho) = ([1_000.0], [3.0_f64.sqrt() * vs], [vs], [2_000.0]);
        let expected = (2.0 - 2.0 / 3.0_f64.sqrt()).sqrt() * vs;
        let counted = group_velocities(&periods, |t| {
            mode_curves(t, &d, &a, &b, &rho, 0, Wave::Rayleigh, 5.0)
        });
        let located = group_velocities(&periods, |t| {
            located_curves(t, &d, &a, &b, &rho, 0, Wave::Rayleigh, 5.0)
        });
        for value in counted[0].iter().chain(&located[0]) {
            assert!(
                (value - expected).abs() <= TOLERANCE / GROUP_PERIOD_FRACTION * expected,
                "{value} {expected}"
            );
        }
    }

    #[test]
    fn the_curves_are_the_same_on_any_number_of_threads() {
        // Each period is searched on its own: dealt to any number of threads, the same bits.
        let (d, a, b, rho) = layered();
        let grid: Vec<f64> = (0..239).map(|k| 1.0 / (120.0 - 0.5 * k as f64)).collect();
        let one = mode_curves(&grid, &d, &a, &b, &rho, 3, Wave::Rayleigh, 5.0);
        for threads in [2, 7, 500] {
            let many = mode_curves_on(threads, &grid, &d, &a, &b, &rho, 3, Wave::Rayleigh, 5.0);
            assert_eq!(many, one, "{threads} threads");
        }
    }

    #[test]
    fn a_folded_pair_is_counted_on_any_axis() {
        // A ground of the steps family whose mode 1 folds back near 18 Hz: there the period
        // equation changes sign at 272.4, 442.6, 674.5 and 939.3 m/s, the middle two a pair
        // the modes below a velocity do not see. Then grounds as steep. On GRID by increasing and
        // by decreasing period and period by period, the same roots, every plain root counted at
        // 18, 6 and 25 Hz.
        let folded = [
            vec![1.424733935, 4.146148834, 4.877858732, 1_000.0],
            vec![302.5359131, 671.5317108, 1_761.049373, 3_778.411761],
            vec![115.4453586, 220.3684078, 536.1069127, 1_454.094352],
            vec![2_076.94307, 1_633.103374, 2_038.215509, 2_063.74164],
        ];
        let grid: Vec<f64> = (0..239).map(|k| 1.0 / (120.0 - 0.5 * k as f64)).collect();
        let reversed: Vec<f64> = grid.iter().rev().copied().collect();
        let singles = [18.0, 6.0, 25.0].map(|f| 1.0 / f);
        for (g, [d, a, b, rho]) in std::iter::once(folded).chain(steep_grounds(40)).enumerate() {
            let what = format!("ground {g}");
            let curves = |t: &[f64]| mode_curves(t, &d, &a, &b, &rho, 2, Wave::Rayleigh, 5.0);
            let up = curves(&grid);
            let mut down = curves(&reversed);
            down.iter_mut().for_each(|curve| curve.reverse());
            let mut alone: Vec<Vec<f64>> = (0..3).map(|_| Vec::with_capacity(grid.len())).collect();
            for &t in &grid {
                for (curve, row) in alone.iter_mut().zip(curves(&[t])) {
                    curve.push(row[0]);
                }
            }
            assert_same_modes(&down, &up, &what);
            assert_same_modes(&alone, &up, &what);
            let at_singles = curves(&singles);
            assert_plain_roots_counted(
                &at_singles,
                &singles,
                Wave::Rayleigh,
                &d,
                &a,
                &b,
                &rho,
                &what,
            );
        }
    }

    /// Each mode of `count` within twice the refinement's tolerance of `reference`'s, and
    /// missing (0) where it is.
    fn assert_same_modes(count: &[Vec<f64>], reference: &[Vec<f64>], what: &str) {
        assert_eq!(count.len(), reference.len(), "{what}");
        for (mode, (found, expected)) in count.iter().zip(reference).enumerate() {
            for (k, (&u, &v)) in found.iter().zip(expected).enumerate() {
                assert!(
                    (u - v).abs() <= 2.0 * TOLERANCE * v,
                    "{what}: mode {mode} at period {k}: {u} against {v}"
                );
            }
        }
    }

    /// Asserts that every sign change of `wave`'s period equation that a plain scan of it (every
    /// 0.01 m/s from the floor, written here on its own) finds below a period's highest root in
    /// `count` is counted there, by a root of its own.
    #[allow(clippy::too_many_arguments)]
    fn assert_plain_roots_counted(
        count: &[Vec<f64>],
        periods: &[f64],
        wave: Wave,
        d: &[f64],
        a: &[f64],
        b: &[f64],
        rho: &[f64],
        what: &str,
    ) {
        let (floor, top) = scan_bounds(a, b);
        for (k, &t) in periods.iter().enumerate() {
            let roots: Vec<f64> = count
                .iter()
                .map(|curve| curve[k])
                .filter(|&v| v > 0.0)
                .collect();
            let Some(&highest) = roots.last() else {
                continue;
            };
            let tolerance = 4.0 * TOLERANCE * highest;
            let at = |c: f64| period_equation(wave, t, c, d, a, b, rho);
            let mut unmatched = roots.iter();
            let (mut c, mut del) = (floor, at(floor));
            while c < (highest + 0.02).min(top) {
                let next = (c + 0.01).min(top);
                let after = at(next);
                if (del < 0.0) != (after < 0.0) && c <= highest + tolerance {
                    let counted =
                        unmatched.any(|&root| c - tolerance <= root && root <= next + tolerance);
                    assert!(
                        counted,
                        "{what}: the root in [{c}, {next}] at {t} s is not counted: {roots:?}"
                    );
                }
                (c, del) = (next, after);
            }
        }
    }

    /// The sign changes of the Rayleigh-wave equation from `low` to `high`, sampled every `step`.
    fn sign_changes(omega: f64, m: &Model, low: f64, high: f64, step: f64) -> f64 {
        let points = ((high - low) / step).ceil().max(1.0) as usize;
        let at = |k: usize| low + (high - low) * k as f64 / points as f64;
        let negative = |k: usize| dltar4(omega / at(k), omega, m) < 0.0;
        let mut before = negative(0);
        let mut changes = 0.0;
        for k in 1..=points {
            let after = negative(k);
            if after != before {
                changes += 1.0;
            }
            before = after;
        }
        changes
    }

    #[test]
    fn the_modes_below_a_velocity_are_the_sign_changes_a_plain_scan_finds_below_it() {
        // Wittrick and Williams' count against a plain scan, every 0.5 m/s from the floor to the
        // half-space's Vs: on layers, behind stiff layers, on two waveguides coupled through a
        // layer (their resonances 0.15 m/s apart at 92 Hz), and under water. The scan samples
        // every 0.01 m/s, and every 0.01 mm/s where that shows fewer sign changes than modes: two
        // waveguides' resonances cross behind stiff layers.
        let buried = of_vs(
            [2.0, 8.0, 10.0, 15.0, 1_000.0],
            [450.0, 150.0, 420.0, 140.0, 900.0],
        );
        let coupled = of_vs(
            [8.25, 20.63, 4.17, 21.92, 15.74, 16.97, 1_000.0],
            [578.7, 324.0, 320.0, 307.4, 319.3, 312.9, 766.0],
        );
        let water = [
            vec![2.0, 30.0, 1_000.0],
            vec![1_500.0, 3_200.0, 4_500.0],
            vec![0.0, 1_800.0, 2_600.0],
            vec![1_000.0, 2_200.0, 2_500.0],
        ];
        let (d, a, b, rho) = layered();
        let grounds = [
            ("layered", [d, a, b, rho].map(|x| x.to_vec())),
            ("stiff crust", stiff_crust().map(|x| x.to_vec())),
            ("buried", buried.map(|x| x.to_vec())),
            ("coupled", coupled.map(|x| x.to_vec())),
            ("water", water),
        ];
        let mut modes = 0.0;
        for (name, [d, a, b, rho]) in &grounds {
            let m = Model::new(d, a, b, rho);
            let (floor, top) = scan_bounds(a, b);
            let high = top.min(b[b.len() - 1]);
            for frequency in [12.0, 31.0, 60.0, 92.0, 117.0] {
                let omega = TWO_PI * frequency;
                let below = |c: f64| modes_below(omega / c, omega, &m);
                let (mut low, mut under) = (floor, below(floor));
                while low < high {
                    let c = (low + 0.5).min(high);
                    let held = below(c) - under;
                    let mut changes = sign_changes(omega, &m, low, c, 0.01);
                    if changes < held {
                        changes = sign_changes(omega, &m, low, c, 1.0e-5);
                    }
                    assert_eq!(held, changes, "{name} at {frequency} Hz, {low} to {c} m/s");
                    (low, under, modes) = (c, under + held, modes + held);
                }
            }
        }
        assert!(modes > 100.0, "{modes} modes");
    }

    #[test]
    fn a_mode_asked_alone_is_the_mode_asked_with_higher_ones() {
        // A random stack's two alike waveguides: at 35.5 and 36 Hz two of their resonances, 0.02
        // and 0.06 m/s apart with no sample between them, lie 0.2 m/s below a third root, the
        // three within one step of 5 m/s.
        let [d, a, b, rho] = of_vs(
            [4.14, 23.405, 13.047, 25.219, 6.538, 20.865, 1_000.0],
            [593.7, 235.2, 246.0, 235.4, 281.2, 233.9, 864.9],
        );
        let periods = [1.0 / 35.5, 1.0 / 36.0];
        for dc in [5.0, FINE_VELOCITY_STEP_M_PER_S] {
            let most = mode_curves(&periods, &d, &a, &b, &rho, 7, Wave::Rayleigh, dc);
            for k in 0..periods.len() {
                let apart = [most[1][k] - most[0][k], most[2][k] - most[0][k]];
                assert!(
                    0.0 < apart[0] && apart[0] < 0.1 && apart[1] < 5.0,
                    "{most:?}"
                );
            }
            for max_mode in 0..7 {
                let curves = mode_curves(&periods, &d, &a, &b, &rho, max_mode, Wave::Rayleigh, dc);
                let what = format!("modes 0 to {max_mode} by {dc} m/s");
                assert_same_modes(&curves, &most[..=max_mode], &what);
                // The samplers' roots, located from the period before by increasing period.
                let increasing = [periods[1], periods[0]];
                let alone =
                    located_curves(&increasing, &d, &a, &b, &rho, max_mode, Wave::Rayleigh, dc)
                        .swap_remove(max_mode);
                let expected = vec![curves[max_mode][1], curves[max_mode][0]];
                assert_same_modes(&[alone], &[expected], &what);
            }
        }
    }

    #[test]
    fn the_count_finds_two_roots_closer_than_its_step() {
        // A 20 m soft layer over bedrock: at high frequencies its higher modes crowd just
        // above its Vs, several in one step of 5 m/s.
        let [d, a, b, rho] = of_vs([20.0, 1_000.0], [150.0, 800.0]);
        let periods: Vec<f64> = (0..=30).map(|k| 1.0 / (120.0 - 2.0 * k as f64)).collect();
        let coarse = mode_curves(&periods, &d, &a, &b, &rho, 5, Wave::Rayleigh, 5.0);
        let fine = mode_curves(
            &periods,
            &d,
            &a,
            &b,
            &rho,
            5,
            Wave::Rayleigh,
            FINE_VELOCITY_STEP_M_PER_S,
        );
        assert_same_modes(&coarse, &fine, "soft layer");
        assert_plain_roots_counted(
            &coarse,
            &periods,
            Wave::Rayleigh,
            &d,
            &a,
            &b,
            &rho,
            "soft layer",
        );
        let close = (0..periods.len())
            .any(|k| (1..=5).any(|n| fine[n - 1][k] > 0.0 && fine[n][k] - fine[n - 1][k] < 5.0));
        assert!(
            close,
            "no two neighbouring modes closer than the step: {fine:?}"
        );
    }

    #[test]
    fn every_root_counted_is_a_root_and_not_a_pole() {
        let (d, a, b, rho) = layered();
        let periods: Vec<f64> = (0..20).map(|k| 1.0 / (60.0 - 2.0 * k as f64)).collect();
        for (name, [d, a, b, rho]) in [("layered", [d, a, b, rho]), ("stiff crust", stiff_crust())]
        {
            // A mode just above its cut-off lies a hair below the top, the half-space's Vs here:
            // past it surf96's equation is not the one counted, so the probe above stops there.
            let top = scan_bounds(&a, &b).1;
            for wave in [Wave::Rayleigh, Wave::Love] {
                let curves = mode_curves(&periods, &d, &a, &b, &rho, 5, wave, 5.0);
                for (mode, curve) in curves.iter().enumerate() {
                    for (&t, &v) in periods.iter().zip(curve) {
                        if v > 0.0 {
                            let at = |c: f64| period_equation(wave, t, c, &d, &a, &b, &rho);
                            let what = format!("{name}, {wave:?} mode {mode} at {t} s: {v}");
                            let above = (v * (1.0 + 4.0 * TOLERANCE)).min(top);
                            let (below, above) = (at(v * (1.0 - 4.0 * TOLERANCE)), at(above));
                            assert!(sign(below) != sign(above), "{what}");
                            let around = at(v * (1.0 - 1e-3)).abs().min(at(v * (1.0 + 1e-3)).abs());
                            assert!(at(v).abs() < 0.01 * around, "{what}: a pole");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_layer_faster_than_the_half_space_is_counted_to_the_fastest_vs() {
        let [d, a, b, rho] = of_vs([1.0, 4.0, 1_000.0], [600.0, 150.0, 400.0]);
        assert_eq!(scan_bounds(&a, &b).1, 600.0);
        let periods: Vec<f64> = (0..40).map(|k| 1.0 / (100.0 - 2.5 * k as f64)).collect();
        let coarse = mode_curves(&periods, &d, &a, &b, &rho, 3, Wave::Rayleigh, 5.0);
        let fine = mode_curves(
            &periods,
            &d,
            &a,
            &b,
            &rho,
            3,
            Wave::Rayleigh,
            FINE_VELOCITY_STEP_M_PER_S,
        );
        assert_same_modes(&coarse, &fine, "faster crust");
        assert_plain_roots_counted(
            &coarse,
            &periods,
            Wave::Rayleigh,
            &d,
            &a,
            &b,
            &rho,
            "faster crust",
        );
        assert!(
            coarse.iter().flatten().any(|&v| v > 400.0),
            "no root above the half-space's Vs: {coarse:?}"
        );
    }

    #[test]
    fn a_water_layer_is_counted_from_its_p_velocity() {
        // Water over ground stiffer than it, so that its P velocity is the slowest velocity.
        let d = [2.0, 30.0, 1_000.0];
        let a = [1_500.0, 3_200.0, 4_500.0];
        let b = [0.0, 1_800.0, 2_600.0];
        let rho = [1_000.0, 2_200.0, 2_500.0];
        assert_eq!(scan_bounds(&a, &b).0, 0.9 * 1_500.0);
        let periods: Vec<f64> = (0..40).map(|k| 1.0 / (120.0 - 2.9 * k as f64)).collect();
        let coarse = mode_curves(&periods, &d, &a, &b, &rho, 2, Wave::Rayleigh, 5.0);
        let fine = mode_curves(
            &periods,
            &d,
            &a,
            &b,
            &rho,
            2,
            Wave::Rayleigh,
            FINE_VELOCITY_STEP_M_PER_S,
        );
        assert_same_modes(&coarse, &fine, "water");
        assert_plain_roots_counted(&coarse, &periods, Wave::Rayleigh, &d, &a, &b, &rho, "water");
        assert!(
            coarse[2].iter().any(|&v| v > 0.0),
            "mode 2 is never found: {coarse:?}"
        );
    }

    #[test]
    fn a_mode_missing_at_some_periods_is_zero_there() {
        let (d, a, b, rho) = layered();
        let periods: Vec<f64> = (0..60).map(|k| 1.0 / (60.0 - k as f64)).collect();
        let curves = mode_curves(&periods, &d, &a, &b, &rho, 1, Wave::Rayleigh, 5.0);
        let m1 = &curves[1];
        assert!(m1[0] > 0.0 && m1[periods.len() - 1] == 0.0, "{m1:?}");
        assert!(curves[0].iter().all(|&v| v > 0.0), "{:?}", curves[0]);
    }
}
