//! Layered Vs models whose number of layers the data choose: reversible-jump Markov chains with
//! parallel tempering. sigpipe's transdimensional.py documents the model, the priors and the
//! moves.

use crate::data::{
    Curve, HALF_SPACE_M, allowed, log_likelihood, misfit, point_count, predicted_velocities, rms,
};
use crate::rng::Random;

/// The new layer's Vs around the one it splits from, on the logarithm.
const BIRTH_SPREAD: f64 = 0.25;
/// The local moves' acceptance aimed at during the burn-in.
const TARGET: f64 = 0.3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Move {
    Birth,
    Death,
    Interface,
    Relocate,
    ShearVelocity,
    Noise,
    Shift,
    Stretch,
}

/// Each move's probability: birth, death, an interface's step, an interface anywhere between its
/// neighbours, a Vs, the noise factor, every Vs, every depth.
const MOVES: [Move; 8] = [
    Move::Birth,
    Move::Death,
    Move::Interface,
    Move::Relocate,
    Move::ShearVelocity,
    Move::Noise,
    Move::Shift,
    Move::Stretch,
];
const WEIGHTS: [f64; 8] = [0.12, 0.12, 0.15, 0.06, 0.29, 0.08, 0.09, 0.09];

/// The data and the priors.
pub struct Space {
    pub curves: Vec<Curve>,
    pub min_shear_velocity: f64, // m/s
    pub max_shear_velocity: f64,
    pub min_depth: f64, // m: the shallowest and deepest interface
    pub max_depth: f64,
    pub max_layer_count: usize,        // the half-space included
    pub min_shear_velocity_ratio: f64, // a layer's Vs over the one above it, at least (0: any)
    pub compressional_to_shear_ratio: f64,
    pub min_noise_factor: f64, // the noise factor's prior (curves.py's NOISE_BOUNDS)
    pub max_noise_factor: f64,
    pub min_thickness_ratio: f64, // a layer's thickness over its top's depth, at least
}

pub struct Settings {
    pub iteration_count: usize,
    pub burn_in_count: usize,
    pub save_every: usize,
    pub temperature_count: usize, // copies of the chain, the first at the posterior
    pub max_temperature: f64,     // the hottest copy's temperature
}

/// The steps of the moves that adapt them, in the logarithm of the values moved.
#[derive(Clone, Copy)]
pub struct Steps {
    pub interface: f64,
    pub shear_velocity: f64,
    pub noise: f64,
    pub shift: f64,
    pub stretch: f64,
}

impl Steps {
    fn of(&mut self, chosen: Move) -> Option<&mut f64> {
        match chosen {
            Move::Interface => Some(&mut self.interface),
            Move::ShearVelocity => Some(&mut self.shear_velocity),
            Move::Noise => Some(&mut self.noise),
            Move::Shift => Some(&mut self.shift),
            Move::Stretch => Some(&mut self.stretch),
            Move::Birth | Move::Death | Move::Relocate => None,
        }
    }
}

/// One tempered copy: its model (the logarithms of its depths, its Vs and its noise factor), fit
/// and steps.
struct Copy {
    log_depths: Vec<f64>,
    log_shear_velocities: Vec<f64>,
    log_noise_factor: f64,
    misfit: f64,
    likelihood: f64,
    predicted_velocities: Vec<Vec<f64>>,
    steps: Steps,
}

/// One chain's kept models (padded with NaN beyond their layers) and how it ran.
pub struct Chain {
    pub layer_counts: Vec<usize>,
    pub depths: Vec<f64>,           // kept x (max_layer_count - 1), m
    pub shear_velocities: Vec<f64>, // kept x max_layer_count, m/s
    pub noise_factors: Vec<f64>,
    pub predicted_velocities: Vec<Vec<f64>>, // per curve: kept x points, by increasing period
    pub rms: Vec<f64>,
    pub proposed: [usize; 8], // each move's, of the first copy
    pub accepted: [usize; 8],
    pub exchanges: (usize, usize), // the exchanges accepted, and tried
    pub steps: Steps,              // the first copy's, after the burn-in
    pub best_depths: Vec<f64>,     // the best model visited (least chi-square), at any temperature
    pub best_shear_velocities: Vec<f64>,
    pub best_chi_square: f64,
}

/// The moves' labels, in the order of Chain's counts.
pub const MOVE_NAMES: [&str; 8] = [
    "birth",
    "death",
    "interface",
    "relocate",
    "shear_velocity",
    "noise_factor",
    "shift",
    "stretch",
];

/// The priors' bounds in the logarithms of the values, and the curves' points.
struct Bounds {
    min_log_shear_velocity: f64,
    max_log_shear_velocity: f64,
    min_log_depth: f64,
    max_log_depth: f64,
    min_log_depth_gap: f64, // between neighbouring interfaces
    point_count: usize,
}

/// A candidate's predicted curves, misfit and log-likelihood.
type Evaluated = (Vec<Vec<f64>>, f64, f64);
/// A kept model: its interfaces' depths, its layers' Vs, its noise factor and its curves.
type Kept = (Vec<f64>, Vec<f64>, f64, Vec<Vec<f64>>);

/// The candidate's predicted curves, misfit and likelihood, or None outside the priors.
fn evaluate(
    space: &Space,
    bounds: &Bounds,
    log_depths: &[f64],
    log_shear_velocities: &[f64],
    log_noise_factor: f64,
) -> Option<Evaluated> {
    if let (Some(&first), Some(&last)) = (log_depths.first(), log_depths.last())
        && (first < bounds.min_log_depth
            || last > bounds.max_log_depth
            || log_depths
                .windows(2)
                .any(|pair| pair[1] - pair[0] < bounds.min_log_depth_gap))
    {
        return None;
    }
    if log_shear_velocities.iter().any(|&log_velocity| {
        log_velocity < bounds.min_log_shear_velocity || log_velocity > bounds.max_log_shear_velocity
    }) {
        return None;
    }
    let shear_velocities: Vec<f64> = log_shear_velocities
        .iter()
        .map(|log_velocity| log_velocity.exp())
        .collect();
    if !allowed(&shear_velocities, space.min_shear_velocity_ratio) {
        return None;
    }
    let mut thicknesses = Vec::with_capacity(shear_velocities.len());
    let mut top = 0.0;
    for log_depth in log_depths {
        let depth = log_depth.exp();
        thicknesses.push(depth - top);
        top = depth;
    }
    thicknesses.push(HALF_SPACE_M);
    let predicted = predicted_velocities(
        &space.curves,
        &thicknesses,
        &shear_velocities,
        space.compressional_to_shear_ratio,
    )?;
    let value = misfit(&space.curves, &predicted);
    let likelihood = log_likelihood(value, log_noise_factor, bounds.point_count);
    Some((predicted, value, likelihood))
}

/// `value` folded back within [min_value, max_value], as by mirrors at its ends.
fn reflect(value: f64, min_value: f64, max_value: f64) -> f64 {
    let span = max_value - min_value;
    let folded = (value - min_value).rem_euclid(2.0 * span);
    min_value
        + if folded <= span {
            folded
        } else {
            2.0 * span - folded
        }
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

/// A model of the priors with few layers, its Vs increasing, whose modes exist.
fn start(space: &Space, bounds: &Bounds, rng: &mut Random) -> Result<Copy, String> {
    for _ in 0..10_000 {
        let layer_count = 1 + rng.integer(space.max_layer_count.min(3));
        let log_depths = sorted(
            (1..layer_count)
                .map(|_| rng.uniform(bounds.min_log_depth, bounds.max_log_depth))
                .collect(),
        );
        let log_shear_velocities = sorted(
            (0..layer_count)
                .map(|_| rng.uniform(bounds.min_log_shear_velocity, bounds.max_log_shear_velocity))
                .collect(),
        );
        let log_noise_factor = space.max_noise_factor.ln();
        if let Some((predicted, value, likelihood)) = evaluate(
            space,
            bounds,
            &log_depths,
            &log_shear_velocities,
            log_noise_factor,
        ) {
            return Ok(Copy {
                log_depths,
                log_shear_velocities,
                log_noise_factor,
                misfit: value,
                likelihood,
                predicted_velocities: predicted,
                steps: Steps {
                    interface: 0.1,
                    shear_velocity: 0.05,
                    noise: 0.1,
                    shift: 0.02,
                    stretch: 0.02,
                },
            });
        }
    }
    Err(
        "No model of the priors has the picked modes over their frequencies, within the Vs ratios \
         allowed: widen the Vs bounds."
            .to_string(),
    )
}

/// One chain and its hotter copies, from random models of the priors.
pub fn run_chain(space: &Space, settings: &Settings, seed: u64) -> Result<Chain, String> {
    let mut rng = Random::new(seed);
    let bounds = Bounds {
        min_log_shear_velocity: space.min_shear_velocity.ln(),
        max_log_shear_velocity: space.max_shear_velocity.ln(),
        min_log_depth: space.min_depth.ln(),
        max_log_depth: space.max_depth.ln(),
        min_log_depth_gap: (1.0 + space.min_thickness_ratio).ln(),
        point_count: point_count(&space.curves),
    };
    let log_shear_velocity_span = bounds.max_log_shear_velocity - bounds.min_log_shear_velocity;
    let (min_log_noise_factor, max_log_noise_factor) =
        (space.min_noise_factor.ln(), space.max_noise_factor.ln());
    let copy_count = settings.temperature_count.max(1);
    let inverse_temperatures: Vec<f64> = (0..copy_count)
        .map(|copy| {
            if copy_count > 1 {
                1.0 / settings
                    .max_temperature
                    .powf(copy as f64 / (copy_count - 1) as f64)
            } else {
                1.0
            }
        })
        .collect();
    let total: f64 = WEIGHTS.iter().sum();
    let mut cumulative = [0.0; 8];
    let mut running = 0.0;
    for (slot, weight) in cumulative.iter_mut().zip(WEIGHTS) {
        running += weight / total;
        *slot = running;
    }
    let log_2pi = (2.0 * std::f64::consts::PI).ln();

    let mut copies: Vec<Copy> = Vec::with_capacity(copy_count);
    for _ in 0..copy_count {
        copies.push(start(space, &bounds, &mut rng)?);
    }
    let mut best = 0;
    for (copy, one) in copies.iter().enumerate() {
        if one.misfit < copies[best].misfit {
            best = copy;
        }
    }
    let mut best_chi_square = copies[best].misfit;
    let mut best_depths: Vec<f64> = copies[best]
        .log_depths
        .iter()
        .map(|log_depth| log_depth.exp())
        .collect();
    let mut best_shear_velocities: Vec<f64> = copies[best]
        .log_shear_velocities
        .iter()
        .map(|log_velocity| log_velocity.exp())
        .collect();

    let mut proposed = [0_usize; 8];
    let mut accepted = [0_usize; 8];
    let mut exchanges = (0_usize, 0_usize);
    let mut kept: Vec<Kept> = Vec::new();

    for iteration in 1..=settings.iteration_count {
        let burning = iteration <= settings.burn_in_count;
        let gain = 1.0 / (1.0 + iteration as f64 / 100.0).powf(0.6);
        for copy in 0..copy_count {
            let draw = rng.random();
            let index = cumulative
                .iter()
                .position(|&share| share >= draw)
                .unwrap_or(MOVES.len() - 1);
            let chosen = MOVES[index];
            let current = &copies[copy];
            let layer_count = current.log_shear_velocities.len();
            let mut log_depths = current.log_depths.clone();
            let mut log_shear_velocities = current.log_shear_velocities.clone();
            let mut log_noise_factor = current.log_noise_factor;
            let mut log_ratio = 0.0; // the log prior and proposal ratio
            match chosen {
                Move::Birth => {
                    if layer_count >= space.max_layer_count {
                        continue;
                    }
                    let depth = rng.uniform(bounds.min_log_depth, bounds.max_log_depth);
                    let place = log_depths.partition_point(|&log_depth| log_depth < depth);
                    let deviation = rng.normal();
                    let new_velocity = log_shear_velocities[place] + BIRTH_SPREAD * deviation;
                    log_depths.insert(place, depth);
                    log_shear_velocities.insert(place + 1, new_velocity);
                    log_ratio = BIRTH_SPREAD.ln() - log_shear_velocity_span.ln()
                        + 0.5 * log_2pi
                        + 0.5 * deviation * deviation;
                }
                Move::Death => {
                    if layer_count <= 1 {
                        continue;
                    }
                    let interface = rng.integer(layer_count - 1);
                    let deviation = (log_shear_velocities[interface + 1]
                        - log_shear_velocities[interface])
                        / BIRTH_SPREAD;
                    log_depths.remove(interface);
                    log_shear_velocities.remove(interface + 1);
                    log_ratio = -BIRTH_SPREAD.ln() + log_shear_velocity_span.ln()
                        - 0.5 * log_2pi
                        - 0.5 * deviation * deviation;
                }
                Move::Interface => {
                    if layer_count <= 1 {
                        continue;
                    }
                    let interface = rng.integer(layer_count - 1);
                    log_depths[interface] += current.steps.interface * rng.normal();
                }
                Move::Relocate => {
                    // Anywhere between its neighbours, whatever its place: an interface whose
                    // depth the data leave between two places crosses to the other at once.
                    if layer_count <= 1 {
                        continue;
                    }
                    let interface = rng.integer(layer_count - 1);
                    let above = if interface > 0 {
                        log_depths[interface - 1] + bounds.min_log_depth_gap
                    } else {
                        bounds.min_log_depth
                    };
                    let below = if interface < layer_count - 2 {
                        log_depths[interface + 1] - bounds.min_log_depth_gap
                    } else {
                        bounds.max_log_depth
                    };
                    if below <= above {
                        continue;
                    }
                    log_depths[interface] = rng.uniform(above, below);
                }
                Move::ShearVelocity => {
                    let layer = rng.integer(layer_count);
                    log_shear_velocities[layer] = reflect(
                        log_shear_velocities[layer] + current.steps.shear_velocity * rng.normal(),
                        bounds.min_log_shear_velocity,
                        bounds.max_log_shear_velocity,
                    );
                }
                Move::Noise => {
                    log_noise_factor = reflect(
                        log_noise_factor + current.steps.noise * rng.normal(),
                        min_log_noise_factor,
                        max_log_noise_factor,
                    );
                }
                Move::Shift => {
                    let shift = current.steps.shift * rng.normal();
                    for log_velocity in &mut log_shear_velocities {
                        *log_velocity += shift;
                    }
                }
                Move::Stretch => {
                    if layer_count <= 1 {
                        continue;
                    }
                    let stretch = current.steps.stretch * rng.normal();
                    for log_depth in &mut log_depths {
                        *log_depth += stretch;
                    }
                }
            }
            if copy == 0 {
                proposed[index] += 1;
            }
            let mut accept = false;
            if let Some((predicted, value, likelihood)) = evaluate(
                space,
                &bounds,
                &log_depths,
                &log_shear_velocities,
                log_noise_factor,
            ) {
                accept = (rng.random() + 1e-300).ln()
                    < inverse_temperatures[copy] * (likelihood - copies[copy].likelihood)
                        + log_ratio;
                if accept {
                    if value < best_chi_square {
                        best_chi_square = value;
                        best_depths = log_depths.iter().map(|log_depth| log_depth.exp()).collect();
                        best_shear_velocities = log_shear_velocities
                            .iter()
                            .map(|log_velocity| log_velocity.exp())
                            .collect();
                    }
                    let moved = &mut copies[copy];
                    moved.log_depths = log_depths;
                    moved.log_shear_velocities = log_shear_velocities;
                    moved.log_noise_factor = log_noise_factor;
                    moved.predicted_velocities = predicted;
                    moved.misfit = value;
                    moved.likelihood = likelihood;
                }
            }
            if copy == 0 && accept {
                accepted[index] += 1;
            }
            if burning && let Some(step) = copies[copy].steps.of(chosen) {
                *step *= (gain * (if accept { 1.0 } else { 0.0 } - TARGET)).exp();
            }
        }

        // Exchanges between neighbouring copies, the even pairs then the odd ones in turn.
        let mut colder = iteration % 2;
        while colder + 1 < copy_count {
            exchanges.1 += 1;
            let exchanged = (rng.random() + 1e-300).ln()
                < (inverse_temperatures[colder] - inverse_temperatures[colder + 1])
                    * (copies[colder + 1].likelihood - copies[colder].likelihood);
            if exchanged {
                exchanges.0 += 1;
                // The models change places; each copy keeps its temperature's steps.
                let (cold, hot) = copies.split_at_mut(colder + 1);
                let (cold, hot) = (&mut cold[colder], &mut hot[0]);
                std::mem::swap(&mut cold.log_depths, &mut hot.log_depths);
                std::mem::swap(
                    &mut cold.log_shear_velocities,
                    &mut hot.log_shear_velocities,
                );
                std::mem::swap(&mut cold.log_noise_factor, &mut hot.log_noise_factor);
                std::mem::swap(&mut cold.misfit, &mut hot.misfit);
                std::mem::swap(&mut cold.likelihood, &mut hot.likelihood);
                std::mem::swap(
                    &mut cold.predicted_velocities,
                    &mut hot.predicted_velocities,
                );
            }
            colder += 2;
        }

        if !burning && (iteration - settings.burn_in_count) % settings.save_every == 0 {
            let cold = &copies[0];
            kept.push((
                cold.log_depths
                    .iter()
                    .map(|log_depth| log_depth.exp())
                    .collect(),
                cold.log_shear_velocities
                    .iter()
                    .map(|log_velocity| log_velocity.exp())
                    .collect(),
                cold.log_noise_factor.exp(),
                cold.predicted_velocities.clone(),
            ));
        }
    }

    let kept_count = kept.len();
    let interface_count = space.max_layer_count - 1;
    let mut depths = vec![f64::NAN; kept_count * interface_count];
    let mut shear_velocities = vec![f64::NAN; kept_count * space.max_layer_count];
    let mut predicted_velocities: Vec<Vec<f64>> = space
        .curves
        .iter()
        .map(|curve| Vec::with_capacity(kept_count * curve.periods.len()))
        .collect();
    let mut layer_counts = Vec::with_capacity(kept_count);
    let mut noise_factors = Vec::with_capacity(kept_count);
    let mut kept_rms = Vec::with_capacity(kept_count);
    for (row, (model_depths, model_velocities, noise_factor, predicted)) in kept.iter().enumerate()
    {
        depths[row * interface_count..row * interface_count + model_depths.len()]
            .copy_from_slice(model_depths);
        shear_velocities
            [row * space.max_layer_count..row * space.max_layer_count + model_velocities.len()]
            .copy_from_slice(model_velocities);
        layer_counts.push(model_velocities.len());
        noise_factors.push(*noise_factor);
        kept_rms.push(rms(&space.curves, predicted));
        for (curve, velocities) in predicted_velocities.iter_mut().zip(predicted) {
            curve.extend_from_slice(velocities);
        }
    }
    Ok(Chain {
        layer_counts,
        depths,
        shear_velocities,
        noise_factors,
        predicted_velocities,
        rms: kept_rms,
        proposed,
        accepted,
        exchanges,
        steps: copies[0].steps,
        best_depths,
        best_shear_velocities,
        best_chi_square,
    })
}
