//! Phase velocities of Rayleigh and Love waves in a layered ground by the thin-layer method
//! (Lysmer 1970; Kausel 1981), every mode at once: a check of the count of `surf96`, with which
//! it shares no numerical code.
//!
//! At each period the ground is cut into sublayers, its displacements quadratic in depth within
//! each one (`Mesh`), the half-space continued by sublayers thickening with depth over a fixed
//! base. The waves of wavenumber k and angular frequency ω then solve T(k) u = 0, T(k) = k²A +
//! kB + G − ω²M, a banded symmetric matrix (`Matrices`): the vertical displacements scaled by i
//! make the Rayleigh waves' real, and the Love waves' B is 0. For each wavenumber, T's negative
//! eigenvalues, which its LDLᵀ factorisation counts as its negative pivots (Sylvester's law of
//! inertia), are the modes slower than c = ω/k at that wavenumber. At ω the count rises by one
//! across a mode whose group velocity is positive and falls by one across one whose group
//! velocity is negative: every Love mode's is positive, and so are Rayleigh modes' where no
//! branch runs backward, and there the count is the number of modes slower than c. Mode n is
//! located where the count rises through n, from below every mode (`locate`), so that no mode
//! can be skipped however close it lies to another. A branch running backward at ω has two
//! roots there, its group velocity positive at one and negative at the other: where the final
//! cut's factorisations show the count falling as the velocity rises, the modes from the count
//! it falls to are left unresolved; where they do not, the two roots cancel in the count, and
//! the numbering above them is shifted by two.
//!
//! A period is solved twice (`curves`): a survey, its sublayers twice as thick, measures the
//! modes' group velocities and bounds their velocities from above (a coarser cut's modes are
//! faster); then the sublayers are cut as the accuracy asks for those modes, and the modes
//! located again, from the survey's, with their group velocities where asked (`group_ratio`, of
//! the final cut's displacements).

use crate::surf96::{VelocityType, Wave};

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// The share of the half-space's Vs below which the modes are resolved: the half-space is
/// continued down to where a mode this fast has decayed, so that the fixed base below it holds
/// the faster modes back.
pub const SHEAR_VELOCITY_FRACTION: f64 = 0.995;

/// A mode's velocity errs by about this constant times the largest (q h)⁴ q²/k² of its
/// sublayers, h their thickness, q the vertical wavenumber of the P and S waves crossing them
/// and k the horizontal one, times c/U, the mode's phase over its group velocity.
const ERROR_SCALE: f64 = 1.5e-3;
/// Rayleigh waves' quadratic displacements follow a nearly incompressible layer only so far: its
/// waves' (q h)⁴ q²/k² is taken (Vp / (INCOMPRESSIBLE Vs))^1.5 times as large where that is
/// above 1.
const INCOMPRESSIBLE: f64 = 2.4;
/// Each sublayer continuing the half-space is this many times as thick as the one above it.
const GROWTH: f64 = 1.25;
/// The half-space is continued down to where a mode at SHEAR_VELOCITY_FRACTION of its Vs has
/// decayed by e^-(DECAY ln(1 / accuracy)).
const DECAY: f64 = 1.0;
/// The modes are located to this share of the accuracy asked.
const LOCATION: f64 = 0.01;
/// The survey's sublayers are this many times as thick, and it locates the modes to this share
/// of their velocity.
const SURVEY_COARSER: f64 = 2.0;
const SURVEY_LOCATION: f64 = 1e-3;
/// The sublayers are thinned for a mode slower in group than in phase velocity down to this
/// share of the thickness the accuracy asks for U = c.
const FINEST: f64 = 0.5;

/// The integrals over a sublayer of thickness h of the products of its three quadratic shape
/// functions (at its top, middle and bottom) N, and of their derivatives N': ∫NᵢNⱼ = h NN/30,
/// ∫Nᵢ'Nⱼ' = DD/(3h) and ∫Nᵢ'Nⱼ = DN/6.
const NN: [[f64; 3]; 3] = [[4.0, 2.0, -1.0], [2.0, 16.0, 2.0], [-1.0, 2.0, 4.0]];
const DD: [[f64; 3]; 3] = [[7.0, -8.0, 1.0], [-8.0, 16.0, -8.0], [1.0, -8.0, 7.0]];
const DN: [[f64; 3]; 3] = [[-3.0, -4.0, 1.0], [4.0, 0.0, -4.0], [-1.0, 4.0, 3.0]];

/// How finely the sublayers cut the ground, and how closely the modes are located.
#[derive(Debug, Clone, Copy)]
struct Rule {
    /// (q h)⁴ q²/k² is at most this to the fourth in each sublayer.
    scale: f64,
    /// Each sublayer continuing the half-space is this many times as thick as the one above.
    growth: f64,
    /// The half-space is continued down to where a mode at SHEAR_VELOCITY_FRACTION of its Vs has
    /// decayed by e^-decay.
    decay: f64,
    /// The modes are located to this share of their velocity.
    location: f64,
}

impl Rule {
    /// The rule for the relative error `accuracy` (0 < accuracy <= 0.01).
    fn of(accuracy: f64) -> Rule {
        Rule {
            scale: (accuracy / ERROR_SCALE).powf(0.25),
            growth: GROWTH,
            decay: DECAY * (1.0 / accuracy).ln(),
            location: LOCATION * accuracy,
        }
    }
}

/// A layer's elastic constants: μ, λ + 2μ and λ, and its density.
#[derive(Debug, Clone, Copy)]
struct Medium {
    mu: f64,
    modulus: f64,
    lambda: f64,
    rho: f64,
}

/// The phase velocity (m/s) of a half-space's Rayleigh wave, its P- and S-wave velocities `a`
/// and `b` (a > b > 0): the root of (2 − x)² − 4√(1 − x b²/a²)√(1 − x) in x = (c/b)², which is
/// negative between 0 and the root and positive from it to 1.
fn rayleigh_velocity(a: f64, b: f64) -> f64 {
    let ratio = (b / a).powi(2);
    let function = |x: f64| (2.0 - x).powi(2) - 4.0 * (1.0 - ratio * x).sqrt() * (1.0 - x).sqrt();
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    loop {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            return b * high.sqrt();
        }
        if function(middle) < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
}

/// The ground as the method takes it: its layers' thicknesses (m, the half-space last), media
/// and wave velocities (P and S for Rayleigh waves, S for Love waves, m/s), its half-space's
/// Vs, and the slowest velocity a mode can have: the least of its layers' Rayleigh velocities,
/// or of their Vs for Love waves.
struct Ground<'a> {
    thickness: &'a [f64],
    media: Vec<Medium>,
    waves: Vec<(f64, f64)>,
    wave: Wave,
    half_space_vs: f64,
    slowest: f64,
}

impl<'a> Ground<'a> {
    fn new(d: &'a [f64], a: &[f64], b: &[f64], rho: &[f64], wave: Wave) -> Self {
        let media = a
            .iter()
            .zip(b)
            .zip(rho)
            .map(|((&a, &b), &rho)| Medium {
                mu: rho * b * b,
                modulus: rho * a * a,
                lambda: rho * (a * a - 2.0 * b * b),
                rho,
            })
            .collect();
        let slowest = match wave {
            Wave::Rayleigh => a
                .iter()
                .zip(b)
                .map(|(&a, &b)| rayleigh_velocity(a, b))
                .fold(f64::INFINITY, f64::min),
            Wave::Love => b.iter().copied().fold(f64::INFINITY, f64::min),
        };
        Ground {
            thickness: d,
            media,
            waves: a.iter().copied().zip(b.iter().copied()).collect(),
            wave,
            half_space_vs: b[b.len() - 1],
            slowest,
        }
    }

    /// Each layer's largest q^(3/2) k^(-1/2) / ω (s/m) over the velocities of the modes up to
    /// `fastest`: q its waves' vertical wavenumber, k the horizontal one, ω the angular
    /// frequency, a sublayer of thickness h erring by about (q h)⁴ q²/k². That is largest at
    /// either end: across the waves that propagate in the layer, at the fastest mode (the
    /// steepest crossing), and across those that decay in it, at the slowest. For Rayleigh
    /// waves, a layer stiffer than the slowest mode bends under it, and errs more: its decaying
    /// waves' taken Vs / slowest times as large; and all its waves' as INCOMPRESSIBLE says.
    fn rates(&self, fastest: f64, out: &mut Vec<f64>) {
        let at = |v: f64, c: f64| (1.0 / (v * v) - 1.0 / (c * c)).abs().powf(0.75) * c.sqrt();
        let slowest = self.slowest;
        out.clear();
        out.extend(self.waves.iter().map(|&(a, b)| match self.wave {
            Wave::Rayleigh => {
                let bending = (b / slowest).powf(0.25);
                let incompressible = (a / (INCOMPRESSIBLE * b)).max(1.0).powf(1.5 / 4.0);
                let wave = |v: f64| (bending * at(v, slowest)).max(at(v, fastest));
                incompressible * wave(a).max(wave(b))
            }
            Wave::Love => at(b, slowest).max(at(b, fastest)),
        }));
    }
}

/// A period's sublayers, top down: each one's thickness (m) and medium.
#[derive(Default)]
struct Mesh {
    sublayers: Vec<(f64, usize)>,
}

impl Mesh {
    /// The sublayers at `period` (s): each layer cut evenly into sublayers no thicker than `scale`
    /// over its rate (`Ground::rates`) and the angular frequency, and the half-space continued from
    /// its own such thickness by sublayers each `rule.growth` times the one above, down to where a
    /// mode at SHEAR_VELOCITY_FRACTION of its Vs has decayed by e^-`rule.decay`.
    fn cut(&mut self, ground: &Ground, rates: &[f64], period: f64, scale: f64, rule: &Rule) {
        self.sublayers.clear();
        let omega = TWO_PI / period;
        let thickest = |j: usize| scale / (omega * rates[j]);
        let layers = ground.thickness.len() - 1;
        for (j, &d) in ground.thickness[..layers].iter().enumerate() {
            let count = (d / thickest(j)).ceil().max(1.0);
            self.sublayers
                .extend(std::iter::repeat_n((d / count, j), count as usize));
        }
        // A mode at SHEAR_VELOCITY_FRACTION of the half-space's Vs decays with depth as e^-(ν z).
        let fastest = SHEAR_VELOCITY_FRACTION * ground.half_space_vs;
        let nu = omega / fastest * (1.0 - SHEAR_VELOCITY_FRACTION * SHEAR_VELOCITY_FRACTION).sqrt();
        let depth = rule.decay / nu;
        let (mut z, mut h) = (0.0, thickest(layers));
        while z < depth {
            self.sublayers.push((h, layers));
            z += h;
            h *= rule.growth;
        }
    }
}

/// T factorised at a velocity c: the modes slower than c (T's negative eigenvalues), those of
/// the ground clamped at its surface (the negative pivots before the surface's), and the
/// surface's stiffness, the product of its pivots: det T over the clamped ground's det, which
/// changes sign at each mode and at each of the clamped ground's.
#[derive(Debug, Clone, Copy)]
struct Inertia {
    negatives: usize,
    interior: usize,
    surface: f64,
}

/// A velocity (m/s) T was factorised at.
#[derive(Debug, Clone, Copy)]
struct Sample {
    c: f64,
    inertia: Inertia,
}

/// The banded matrices of a period's sublayers, A, B, C = G − ω²M and M, each its lower band by
/// columns (`width` entries a column: the diagonal and those below it), numbered from the base
/// up, the base's displacements fixed at 0; T(k)'s factorisation, and a vector.
struct Matrices {
    /// The displacements a node holds: horizontal and vertical (Rayleigh), or transverse (Love).
    per_node: usize,
    width: usize,
    order: usize,
    omega: f64,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    m: Vec<f64>,
    work: Vec<f64>,
    vector: Vec<f64>,
}

impl Matrices {
    fn new(wave: Wave) -> Self {
        let per_node = match wave {
            Wave::Rayleigh => 2,
            Wave::Love => 1,
        };
        Matrices {
            per_node,
            // A sublayer's three nodes couple: its displacements, 6 (Rayleigh) or 3 (Love).
            width: 3 * per_node,
            order: 0,
            omega: 0.0,
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
            m: Vec::new(),
            work: Vec::new(),
            vector: Vec::new(),
        }
    }

    /// Room for the matrices of `sublayers` sublayers, so that no period with as many or fewer
    /// allocates.
    fn reserve(&mut self, sublayers: usize) {
        let order = 2 * sublayers * self.per_node;
        let entries = order * self.width;
        for band in [&mut self.a, &mut self.c, &mut self.m] {
            band.reserve(entries);
        }
        if self.per_node == 2 {
            self.b.reserve(entries);
        }
        self.work.reserve(entries + self.width * self.width);
        self.vector.reserve(order);
    }

    /// The matrices of `mesh` at angular frequency `omega`, from each sublayer's.
    fn assemble(&mut self, mesh: &Mesh, media: &[Medium], omega: f64) {
        let (per_node, width) = (self.per_node, self.width);
        // Two nodes a sublayer and the surface's, less the base's (fixed).
        self.order = 2 * mesh.sublayers.len() * per_node;
        self.omega = omega;
        let (order, entries) = (self.order, self.order * width);
        for band in [&mut self.a, &mut self.c, &mut self.m] {
            band.clear();
            band.resize(entries, 0.0);
        }
        self.b.clear();
        if per_node == 2 {
            self.b.resize(entries, 0.0);
        }
        let squared = omega * omega;
        // Numbered from the base up, so that the surface's displacements are factorised last.
        let add = |band: &mut [f64], row: usize, column: usize, value: f64| {
            if row < order {
                band[(order - 1 - row) * width + row - column] += value;
            }
        };
        for (e, &(h, j)) in mesh.sublayers.iter().enumerate() {
            let m = media[j];
            let first = 2 * e * per_node;
            for i in 0..3 {
                for k in 0..=i {
                    let nn = h * NN[i][k] / 30.0;
                    let dd = DD[i][k] / (3.0 * h);
                    let mass = m.rho * nn;
                    if per_node == 1 {
                        let (row, column) = (first + i, first + k);
                        add(&mut self.a, row, column, m.mu * nn);
                        add(&mut self.c, row, column, m.mu * dd - squared * mass);
                        add(&mut self.m, row, column, mass);
                    } else {
                        let (u, v) = (first + 2 * i, first + 2 * k);
                        add(&mut self.a, u, v, m.modulus * nn);
                        add(&mut self.c, u, v, m.mu * dd - squared * mass);
                        add(&mut self.m, u, v, mass);
                        add(&mut self.a, u + 1, v + 1, m.mu * nn);
                        add(&mut self.c, u + 1, v + 1, m.modulus * dd - squared * mass);
                        add(&mut self.m, u + 1, v + 1, mass);
                    }
                }
                if per_node == 2 {
                    // B couples node i's horizontal displacement to node k's vertical one:
                    // ∫(μ Nᵢ' Nₖ − λ Nᵢ Nₖ').
                    for k in 0..3 {
                        let (u, w) = (first + 2 * i, first + 2 * k + 1);
                        let value = (m.mu * DN[i][k] - m.lambda * DN[k][i]) / 6.0;
                        add(&mut self.b, u.max(w), u.min(w), value);
                    }
                }
            }
        }
    }

    /// T(k) = k²A + kB + C factorised as LDLᵀ from the base up, without pivoting, as the band
    /// keeps, the factor kept in `work` (each column's pivot, then T's entries below it, which
    /// the pivot divides into L's). Its negative eigenvalues are its negative pivots
    /// (Sylvester's law of inertia), the surface's last; a zero pivot is taken as a tiny
    /// negative one, T perturbed by the floats' resolution of the entries below it.
    fn factorise(&mut self, k: f64) -> Inertia {
        match self.width {
            3 => self.factorise_band::<3>(k),
            6 => self.factorise_band::<6>(k),
            width => unreachable!("a band of width {width}"),
        }
    }

    /// `factorise` for a band of width W: each column of T assembled just before the first
    /// pivot that updates it, past the last ones a margin of zeros, so that every pivot updates
    /// the next W - 1 columns whole.
    fn factorise_band<const W: usize>(&mut self, k: f64) -> Inertia {
        let (order, per_node) = (self.order, self.per_node);
        let squared = k * k;
        let (a, b, c) = (&self.a, &self.b, &self.c);
        let column_of = |j: usize, out: &mut [f64]| {
            let entries = j * W..(j + 1) * W;
            if b.is_empty() {
                for ((out, a), c) in out.iter_mut().zip(&a[entries.clone()]).zip(&c[entries]) {
                    *out = squared * a + c;
                }
            } else {
                let values = a[entries.clone()]
                    .iter()
                    .zip(&b[entries.clone()])
                    .zip(&c[entries]);
                for (out, ((a, b), c)) in out.iter_mut().zip(values) {
                    *out = squared * a + k * b + c;
                }
            }
        };
        let work = &mut self.work;
        work.clear();
        work.resize((order + W) * W, 0.0);
        for j in 0..(W - 1).min(order) {
            column_of(j, &mut work[j * W..(j + 1) * W]);
        }
        let mut inertia = Inertia {
            negatives: 0,
            interior: 0,
            surface: 1.0,
        };
        for j in 0..order {
            if j + W - 1 < order {
                let next = j + W - 1;
                column_of(next, &mut work[next * W..(next + 1) * W]);
            }
            let mut column = [0.0; W];
            column.copy_from_slice(&work[j * W..(j + 1) * W]);
            if column[0] == 0.0 {
                let scale = column[1..]
                    .iter()
                    .fold(0.0_f64, |most, v| most.max(v.abs()));
                column[0] = -f64::EPSILON * scale.max(f64::MIN_POSITIVE);
                work[j * W] = column[0];
            }
            let pivot = column[0];
            if j + per_node >= order {
                inertia.surface *= pivot;
            } else if pivot < 0.0 {
                inertia.interior += 1;
            }
            if pivot < 0.0 {
                inertia.negatives += 1;
            }
            let inverse = 1.0 / pivot;
            let following = &mut work[(j + 1) * W..(j + W) * W];
            for q in 1..W {
                let factor = column[q] * inverse;
                for p in q..W {
                    following[(q - 1) * W + p - q] -= factor * column[p];
                }
            }
        }
        inertia
    }

    /// `vector` replaced by T⁻¹ `vector`, from the factor `factorise` left.
    fn solve(&mut self) {
        let (order, width) = (self.order, self.width);
        let (work, x) = (&self.work, &mut self.vector);
        for j in 0..order {
            let (pivot, value) = (work[j * width], x[j]);
            for q in 1..width.min(order - j) {
                x[j + q] -= work[j * width + q] / pivot * value;
            }
            x[j] = value / pivot;
        }
        for j in (0..order).rev() {
            let pivot = work[j * width];
            let mut value = x[j];
            for q in 1..width.min(order - j) {
                value -= work[j * width + q] / pivot * x[j + q];
            }
            x[j] = value;
        }
    }

    /// xᵀ S x for the band S and the vector x.
    fn quadratic(&self, band: &[f64], x: &[f64]) -> f64 {
        let width = self.width;
        (0..self.order)
            .map(|j| {
                let column = &band[j * width..(j + 1) * width];
                let off: f64 = (1..width.min(self.order - j))
                    .map(|q| column[q] * x[j + q])
                    .sum();
                x[j] * (column[0] * x[j] + 2.0 * off)
            })
            .sum()
    }

    /// U/c, the group over the phase velocity of the mode at wavenumber `k`, T having last been
    /// factorised that close to the mode that it is about singular: from the mode's
    /// displacements φ, found by inverse iteration, U/c = φᵀ(2k²A + kB)φ / (2ω² φᵀMφ). Positive
    /// at every mode `locate` finds, as the count rises across it, unless two modes closer than
    /// its bracket mix their displacements, which can make it any value.
    fn group_ratio(&mut self, k: f64) -> f64 {
        self.vector.clear();
        self.vector.resize(self.order, 1.0);
        for _ in 0..2 {
            self.solve();
            let norm = self.vector.iter().map(|v| v * v).sum::<f64>().sqrt();
            self.vector.iter_mut().for_each(|v| *v /= norm);
        }
        let x = &self.vector;
        let horizontal = 2.0 * k * k * self.quadratic(&self.a, x)
            + if self.b.is_empty() {
                0.0
            } else {
                k * self.quadratic(&self.b, x)
            };
        horizontal / (2.0 * self.omega * self.omega * self.quadratic(&self.m, x))
    }
}

/// The velocities (m/s) of modes 0 to `out.len() - 1` at angular frequency `omega`, each
/// located to `location` of itself from the count of the modes slower than a velocity, from
/// below every mode up to `top`, with their U/c in `ratios` if given. Mode n lies where the
/// count rises through n: its bracket, first narrowed by T's factorisations at the velocities
/// `hints[n]` (if any), is halved until it holds that mode alone and none of the clamped
/// ground's, then narrowed by Illinois' regula falsi on the surface's stiffness, the count
/// saying on which side of the mode each velocity lies. 0 for the modes at or above `top`, and
/// for those from the count the velocities factorised at (`samples`) fall to, where the count
/// falls as the velocity rises (a branch running backward).
#[allow(clippy::too_many_arguments)]
fn locate(
    matrices: &mut Matrices,
    samples: &mut Vec<Sample>,
    omega: f64,
    (floor, top): (f64, f64),
    location: f64,
    hints: &[(f64, f64)],
    out: &mut [f64],
    mut ratios: Option<&mut [f64]>,
) {
    let at = |matrices: &mut Matrices, c: f64| Sample {
        c,
        inertia: matrices.factorise(omega / c),
    };
    samples.clear();
    let mut lowest = at(matrices, floor);
    while lowest.inertia.negatives > 0 {
        lowest = at(matrices, 0.5 * lowest.c);
        assert!(lowest.c > 0.0, "no velocity is below every mode");
    }
    let highest = at(matrices, top);
    samples.extend([lowest, highest]);
    out.fill(0.0);
    if let Some(ratios) = ratios.as_deref_mut() {
        ratios.fill(0.0);
    }
    for n in 0..out.len().min(highest.inertia.negatives) {
        // The bracket the samples give: the fastest with at most n modes below it, and the
        // slowest with more.
        let bracket = |samples: &[Sample]| {
            let (mut low, mut high) = (lowest, highest);
            for &sample in samples {
                if sample.inertia.negatives <= n {
                    if sample.c > low.c {
                        low = sample;
                    }
                } else if sample.c < high.c {
                    high = sample;
                }
            }
            (low, high)
        };
        if let Some(&(below, above)) = hints.get(n) {
            for c in [below, above] {
                let (low, high) = bracket(samples);
                if c > low.c && c < high.c {
                    samples.push(at(matrices, c));
                }
            }
        }
        let (mut low, mut high) = bracket(samples);
        if low.c >= high.c {
            break;
        }
        // The velocity T was last factorised at, and Illinois' factor on the stiffness at the
        // end kept twice in a row.
        let mut last = f64::NAN;
        let (mut low_weight, mut high_weight, mut kept) = (1.0, 1.0, 0_i8);
        while high.c - low.c > location * high.c {
            let middle = 0.5 * (low.c + high.c);
            let mut c = middle;
            let alone = low.inertia.negatives == n
                && high.inertia.negatives == n + 1
                && low.inertia.interior == high.inertia.interior;
            if alone {
                let (f_low, f_high) = (
                    low_weight * low.inertia.surface,
                    high_weight * high.inertia.surface,
                );
                c = low.c + (high.c - low.c) * f_low / (f_low - f_high);
                // At least half the tolerance from either end, so that a mode that close to
                // one is bracketed by the next step.
                let step = 0.5 * location * high.c;
                c = if c > low.c && c < high.c {
                    c.clamp(low.c + step, high.c - step)
                } else {
                    middle
                };
            }
            if c <= low.c || c >= high.c {
                break;
            }
            let sample = at(matrices, c);
            last = c;
            samples.push(sample);
            if sample.inertia.negatives <= n {
                low = sample;
                low_weight = 1.0;
                if kept < 0 {
                    high_weight *= 0.5;
                }
                kept = -1;
            } else {
                high = sample;
                high_weight = 1.0;
                if kept > 0 {
                    low_weight *= 0.5;
                }
                kept = 1;
            }
        }
        out[n] = 0.5 * (low.c + high.c);
        if let Some(ratios) = ratios.as_deref_mut() {
            if !(last >= low.c && last <= high.c) {
                matrices.factorise(omega / out[n]);
            }
            ratios[n] = matrices.group_ratio(omega / out[n]);
        }
    }
    // Where the count falls as the velocity rises, the modes are not numbered from the count it
    // falls to.
    samples.sort_unstable_by(|x, y| x.c.total_cmp(&y.c));
    let (mut most, mut from) = (0, out.len());
    for sample in samples.iter() {
        let count = sample.inertia.negatives;
        if count < most {
            from = from.min(count);
        }
        most = most.max(count);
    }
    out[from..].fill(0.0);
    if let Some(ratios) = ratios {
        ratios[from..].fill(0.0);
    }
}

/// `thin_layer_curves` by `rule`.
#[allow(clippy::too_many_arguments)]
fn curves(
    t: &[f64],
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    max_mode: usize,
    wave: Wave,
    velocity_type: VelocityType,
    rule: &Rule,
) -> Vec<Vec<f64>> {
    let mut curves = vec![vec![0.0; t.len()]; max_mode + 1];
    let Some(shortest) = t.iter().copied().reduce(f64::min) else {
        return curves;
    };
    let ground = Ground::new(d, a, b, rho, wave);
    let bounds = (
        0.9 * ground.slowest,
        SHEAR_VELOCITY_FRACTION * ground.half_space_vs,
    );
    let survey = Rule {
        scale: SURVEY_COARSER * rule.scale,
        decay: rule.decay - 4.0 * SURVEY_COARSER.ln(),
        location: SURVEY_LOCATION,
        ..*rule
    };
    // The survey's error, for U = c: each mode's bracket in the final cut is below the survey's
    // by up to it over U/c, and more.
    let error = SURVEY_COARSER.powi(4) * ERROR_SCALE * rule.scale.powi(4);
    let mut full = Vec::with_capacity(d.len());
    ground.rates(bounds.1, &mut full);
    let mut rates = full.clone();
    let mut mesh = Mesh::default();
    let mut matrices = Matrices::new(wave);
    // The shortest period cut the finest cuts the most sublayers: room for them, and a few more
    // for rounding.
    mesh.cut(&ground, &full, shortest, FINEST * rule.scale, rule);
    mesh.sublayers.reserve(4);
    matrices.reserve(mesh.sublayers.len() + 4);
    let mut samples = Vec::with_capacity(64 * (max_mode + 1) + 2);
    let (mut surveyed, mut modes) = (vec![0.0; max_mode + 1], vec![0.0; max_mode + 1]);
    let mut ratios = vec![0.0; max_mode + 1];
    let mut hints = Vec::with_capacity(max_mode + 1);
    for (k, &period) in t.iter().enumerate() {
        let omega = TWO_PI / period;
        mesh.cut(&ground, &full, period, survey.scale, &survey);
        matrices.assemble(&mesh, &ground.media, omega);
        locate(
            &mut matrices,
            &mut samples,
            omega,
            bounds,
            survey.location,
            &[],
            &mut surveyed,
            Some(&mut ratios),
        );
        // The sublayers the modes surveyed ask for: thinner for those slower in group than in
        // phase velocity, as their error grows by c/U, and their waves crossing steeply up to
        // the fastest of them only (the survey's modes are faster than the method's), or to
        // the top where some lie beyond it.
        let found = surveyed.iter().take_while(|&&c| c > 0.0).count();
        let least = ratios[..found].iter().copied().fold(1.0_f64, f64::min);
        let finer = least.max(0.0).powf(0.25).max(FINEST);
        if found == surveyed.len() {
            let fastest = surveyed[found - 1] * (1.0 + 4.0 * SURVEY_LOCATION);
            ground.rates(fastest.min(bounds.1), &mut rates);
        } else {
            rates.copy_from_slice(&full);
        }
        hints.clear();
        hints.extend(surveyed[..found].iter().zip(&ratios).map(|(&c, &ratio)| {
            let width = 4.0 * error / ratio.max(FINEST.powi(4)) + 2.0 * SURVEY_LOCATION;
            (c * (1.0 - width), c * (1.0 + 2.0 * SURVEY_LOCATION))
        }));
        mesh.cut(&ground, &rates, period, finer * rule.scale, rule);
        matrices.assemble(&mesh, &ground.media, omega);
        let group = velocity_type == VelocityType::Group;
        locate(
            &mut matrices,
            &mut samples,
            omega,
            bounds,
            rule.location,
            &hints,
            &mut modes,
            group.then_some(&mut ratios[..]),
        );
        for ((curve, &c), &ratio) in curves.iter_mut().zip(&modes).zip(&ratios) {
            curve[k] = if group { c * ratio } else { c };
        }
    }
    curves
}

/// The velocities (m/s) of `velocity_type` of `wave`'s modes 0 to `max_mode` (0: the fundamental),
/// a row each, at the periods `t` (s, positive, in any order) of the layered ground of thicknesses
/// `d` (m, the last one's ignored: a half-space), P- and S-wave velocities `a` and `b` (m/s, Vs > 0,
/// and Vp > Vs for Rayleigh waves) and densities `rho` (kg/m³), top down, by the thin-layer method
/// to the relative error `accuracy` (0 < accuracy <= 0.01): their phase velocities, or their group
/// velocities, of the final cut's displacements (`group_ratio`), whose error is up to five times
/// the phase velocities' (theirs grows as k⁴, and U = c + k dc/dk); 0 where the method does not
/// resolve a mode: at or above SHEAR_VELOCITY_FRACTION of the half-space's Vs, and from where the
/// final cut's factorisations show the count falling as the velocity rises (a branch running
/// backward, its group velocity negative); a backward branch they do not show shifts the numbering
/// above it by two (see the module).
#[allow(clippy::too_many_arguments)]
pub fn thin_layer_curves(
    t: &[f64],
    d: &[f64],
    a: &[f64],
    b: &[f64],
    rho: &[f64],
    max_mode: usize,
    wave: Wave,
    velocity_type: VelocityType,
    accuracy: f64,
) -> Vec<Vec<f64>> {
    assert!(
        accuracy > 0.0 && accuracy <= 0.01,
        "the accuracy must be in (0, 0.01], got {accuracy}"
    );
    assert!(b.iter().all(|&v| v > 0.0), "every layer needs Vs > 0");
    curves(
        t,
        d,
        a,
        b,
        rho,
        max_mode,
        wave,
        velocity_type,
        &Rule::of(accuracy),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Matrices of `order` displacements whose T(0) is `diagonal` on the diagonal and -1 at
    /// `offset` below it (A, B and M zero).
    fn banded(width: usize, order: usize, offset: usize, diagonal: f64) -> Matrices {
        let mut matrices = Matrices::new(if width == 6 {
            Wave::Rayleigh
        } else {
            Wave::Love
        });
        matrices.order = order;
        matrices.a = vec![0.0; order * width];
        matrices.c = vec![0.0; order * width];
        for j in 0..order {
            matrices.c[j * width] = diagonal;
            if j + offset < order {
                matrices.c[j * width + offset] = -1.0;
            }
        }
        matrices
    }

    #[test]
    fn the_negative_pivots_count_the_negative_eigenvalues() {
        // tridiag(-1, 2, -1) of order n has eigenvalues 2 - 2 cos(jπ / (n + 1)); coupled two
        // apart in a band of width 6 it is two such matrices, interleaved.
        let n = 40;
        for shift in [0.05, 0.5, 1.3, 2.0, 3.1, 3.99] {
            let below = (1..=n)
                .filter(|&j| {
                    2.0 - 2.0 * (j as f64 * std::f64::consts::PI / (n + 1) as f64).cos() < shift
                })
                .count();
            let tridiagonal = banded(3, n, 1, 2.0 - shift).factorise(0.0);
            let interleaved = banded(6, 2 * n, 2, 2.0 - shift).factorise(0.0);
            assert_eq!(tridiagonal.negatives, below, "shift {shift}");
            assert_eq!(interleaved.negatives, 2 * below, "shift {shift}");
        }
    }

    /// Matrices whose T(k) is diagonal, k² + b k + c on each entry for each (b, c) of `entries`,
    /// the surface's two entries (the last) never singular: at ω = 1, an entry (0, -1/c₀²) is a
    /// mode at c₀, its group velocity positive, and (-(1/c₁ + 1/c₂), 1/(c₁ c₂)) a branch running
    /// backward between c₁ and c₂, two roots of opposite group velocities.
    fn diagonal(entries: &[(f64, f64)]) -> Matrices {
        let mut matrices = Matrices::new(Wave::Rayleigh);
        let all: Vec<(f64, f64)> = entries.iter().copied().chain([(0.0, 1.0); 2]).collect();
        matrices.order = all.len();
        let width = matrices.width;
        matrices.a = vec![0.0; all.len() * width];
        matrices.b = vec![0.0; all.len() * width];
        matrices.c = vec![0.0; all.len() * width];
        for (j, &(b, c)) in all.iter().enumerate() {
            (matrices.a[j * width], matrices.b[j * width]) = (1.0, b);
            matrices.c[j * width] = c;
        }
        matrices
    }

    /// The modes `locate` finds (ω = 1) of `diagonal(entries)` from 0.5 to 5 m/s.
    fn located(entries: &[(f64, f64)], modes: usize) -> Vec<f64> {
        let (mut samples, mut out) = (Vec::new(), vec![0.0; modes]);
        let mut matrices = diagonal(entries);
        locate(
            &mut matrices,
            &mut samples,
            1.0,
            (0.5, 5.0),
            1e-9,
            &[],
            &mut out,
            None,
        );
        out
    }

    #[test]
    fn a_branch_running_backward_unresolves_the_modes_from_it_where_the_count_shows_it() {
        // Modes at 1, 3 and 4 m/s, and a branch backward between 1.5 and 2: the first halving
        // (2.75) counts 1, the second (1.625) 2, so the count falls as the velocity rises.
        let mode = |c: f64| (0.0, -1.0 / (c * c));
        let backward = |c1: f64, c2: f64| (-(1.0 / c1 + 1.0 / c2), 1.0 / (c1 * c2));
        let out = located(&[mode(1.0), backward(1.5, 2.0), mode(3.0), mode(4.0)], 4);
        assert!((out[0] - 1.0).abs() < 1e-8, "{out:?}");
        assert_eq!(out[1..], [0.0; 3], "{out:?}");
    }

    #[test]
    fn a_fall_the_samples_show_after_a_mode_is_located_unresolves_it_too() {
        // Modes at 1, 2, 4 and 4.5 m/s, and a branch backward between 2.5 and 2.8: mode 2 is
        // bracketed before any velocity factorised at lies between 2.8 and 4, which mode 3's
        // first halving (3.875, counting 2 above 2.75's 3) brings.
        let mode = |c: f64| (0.0, -1.0 / (c * c));
        let backward = |c1: f64, c2: f64| (-(1.0 / c1 + 1.0 / c2), 1.0 / (c1 * c2));
        let entries = [
            mode(1.0),
            mode(2.0),
            backward(2.5, 2.8),
            mode(4.0),
            mode(4.5),
        ];
        let out = located(&entries, 4);
        for (found, expected) in out[..2].iter().zip([1.0, 2.0]) {
            assert!((found - expected).abs() < 1e-8, "{out:?}");
        }
        assert_eq!(out[2..], [0.0; 2], "{out:?}");
    }

    #[test]
    fn a_branch_running_backward_the_count_misses_shifts_the_numbering_above_it_by_two() {
        // Modes at 1, 2, 3 and 4 m/s, and a branch backward between 2.70 and 2.71 that no
        // velocity factorised at falls in: its two roots cancel in the count, so modes 2 and 3
        // are the fifth and sixth roots.
        let mode = |c: f64| (0.0, -1.0 / (c * c));
        let backward = |c1: f64, c2: f64| (-(1.0 / c1 + 1.0 / c2), 1.0 / (c1 * c2));
        let entries = [
            mode(1.0),
            mode(2.0),
            backward(2.70, 2.71),
            mode(3.0),
            mode(4.0),
        ];
        let out = located(&entries, 4);
        for (found, expected) in out.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!((found - expected).abs() < 1e-8, "{out:?}");
        }
    }

    #[test]
    fn a_poisson_half_space_has_its_rayleigh_wave_and_no_other_mode() {
        // Vp = √3 Vs: the Rayleigh wave at √(2 - 2/√3) of Vs.
        let vs = 300.0;
        let expected = (2.0 - 2.0 / 3.0_f64.sqrt()).sqrt() * vs;
        assert!((rayleigh_velocity(3.0_f64.sqrt() * vs, vs) - expected).abs() < 1e-9);
        let periods: Vec<f64> = [5.0, 20.0, 60.0, 150.0].map(|f| 1.0 / f).to_vec();
        for accuracy in [1e-4, 1e-3] {
            let curves = thin_layer_curves(
                &periods,
                &[1_000.0],
                &[3.0_f64.sqrt() * vs],
                &[vs],
                &[2_000.0],
                1,
                Wave::Rayleigh,
                VelocityType::Phase,
                accuracy,
            );
            for (&m0, &m1) in curves[0].iter().zip(&curves[1]) {
                assert!(
                    (m0 - expected).abs() <= accuracy * expected,
                    "{m0} {expected}"
                );
                assert_eq!(m1, 0.0);
            }
        }
    }

    #[test]
    fn a_poisson_half_spaces_group_velocity_is_its_phase_velocity() {
        // Its Rayleigh wave does not disperse: the final cut's displacements give it its phase
        // velocity as its group velocity, within five times the accuracy (a phase velocity's error
        // grows as k⁴ in sublayers of one thickness, and U = c + k dc/dk takes five times it).
        let vs = 300.0;
        let expected = (2.0 - 2.0 / 3.0_f64.sqrt()).sqrt() * vs;
        let periods: Vec<f64> = [5.0, 20.0, 60.0, 150.0].map(|f| 1.0 / f).to_vec();
        let curves = thin_layer_curves(
            &periods,
            &[1_000.0],
            &[3.0_f64.sqrt() * vs],
            &[vs],
            &[2_000.0],
            0,
            Wave::Rayleigh,
            VelocityType::Group,
            1e-4,
        );
        for &group in &curves[0] {
            assert!(
                (group - expected).abs() <= 5e-4 * expected,
                "{group} {expected}"
            );
        }
    }

    #[test]
    fn love_modes_of_a_layer_over_a_half_space_solve_their_equation() {
        // tan(ωh q₁) = μ₂ q₂ / (μ₁ q₁): its sign changes across each mode, within the accuracy.
        let (h, b1, rho1, b2, rho2) = (8.0, 180.0, 1_800.0, 450.0, 2_100.0);
        let equation = |frequency: f64, c: f64| {
            let q1 = (1.0 / (b1 * b1) - 1.0 / (c * c)).sqrt();
            let q2 = (1.0 / (c * c) - 1.0 / (b2 * b2)).sqrt();
            let phase = TWO_PI * frequency * h * q1;
            phase.sin() * rho1 * b1 * b1 * q1 - phase.cos() * rho2 * b2 * b2 * q2
        };
        let frequencies = [15.0, 40.0, 75.0];
        let periods: Vec<f64> = frequencies.iter().map(|f| 1.0 / f).collect();
        let curves = thin_layer_curves(
            &periods,
            &[h, 1_000.0],
            &[400.0, 1_000.0],
            &[b1, b2],
            &[rho1, rho2],
            5,
            Wave::Love,
            VelocityType::Phase,
            1e-4,
        );
        let mut found = 0;
        for (k, &frequency) in frequencies.iter().enumerate() {
            for curve in &curves {
                let c = curve[k];
                if c > 0.0 {
                    found += 1;
                    let (below, above) = (c * (1.0 - 2e-4), c * (1.0 + 1e-6));
                    assert!(
                        equation(frequency, below).signum() != equation(frequency, above).signum(),
                        "{frequency} Hz: {c}"
                    );
                }
            }
        }
        assert!(found >= 9, "{curves:?}");
    }

    #[test]
    fn modes_are_in_order_below_the_limit_and_alike_in_any_order_of_the_periods() {
        // A stiff crust faster than the half-space over soft soil.
        let (d, b) = ([1.0, 4.0, 1_000.0], [600.0, 150.0, 400.0]);
        let (a, rho) = (b.map(|v| 2.0 * v), [2_000.0, 1_800.0, 2_100.0]);
        let periods: Vec<f64> = (0..40).map(|k| 1.0 / (100.0 - 2.4 * k as f64)).collect();
        let reversed: Vec<f64> = periods.iter().rev().copied().collect();
        let curves = thin_layer_curves(
            &periods,
            &d,
            &a,
            &b,
            &rho,
            4,
            Wave::Rayleigh,
            VelocityType::Phase,
            1e-4,
        );
        let backward = thin_layer_curves(
            &reversed,
            &d,
            &a,
            &b,
            &rho,
            4,
            Wave::Rayleigh,
            VelocityType::Phase,
            1e-4,
        );
        for k in 0..periods.len() {
            let column: Vec<f64> = curves.iter().map(|curve| curve[k]).collect();
            let resolved = column.iter().take_while(|&&c| c > 0.0).count();
            assert!(resolved >= 1, "{column:?}");
            assert!(column[resolved..].iter().all(|&c| c == 0.0), "{column:?}");
            assert!(column[..resolved].windows(2).all(|pair| pair[0] <= pair[1]));
            assert!(
                column[resolved - 1] < SHEAR_VELOCITY_FRACTION * 400.0,
                "{column:?}"
            );
            for (curve, other) in curves.iter().zip(&backward) {
                assert_eq!(curve[k], other[periods.len() - 1 - k]);
            }
        }
    }
}
