//! Layered Vs models with the layers given: the chains run together by DREAM(ZS). sigpipe's
//! dream.py documents the method (ter Braak and Vrugt 2008, Vrugt 2016).

use crate::data::{Curve, allowed, log_likelihood, misfit, point_count, predicted_velocities, rms};
use crate::rng::Random;

/// DREAM(ZS)'s settings (Vrugt 2016): pairs of past states summed in a proposal, the jump
/// between modes, the snooker's share, the archive's pace, the crossover values, and the noise
/// added.
const PAIRS: usize = 3;
const JUMP_EVERY: usize = 5;
const SNOOKER: f64 = 0.1;
const ARCHIVE_EVERY: usize = 10;
const CROSSOVERS: usize = 3;
const SPREAD: f64 = 0.1; // each difference scaled by 1 +- this
const JITTER: f64 = 1e-6; // added to each move, on the unit cube

/// The curves, the parameters sampled and their priors, and where each value goes.
pub struct Problem {
    pub curves: Vec<Curve>,
    pub min_values: Vec<f64>, // each sampled parameter's prior bounds
    pub max_values: Vec<f64>,
    pub shear_velocities: Vec<f64>, // the layers' Vs, the fixed ones in place (NaN where sampled)
    pub thicknesses: Vec<f64>,      // the layers' thicknesses, the same way
    pub shear_velocity_indices: Vec<usize>, // the sampled Vs' places in the values, top down
    pub shear_velocity_layer_indices: Vec<usize>, // and their layers
    pub thickness_indices: Vec<usize>,
    pub thickness_layer_indices: Vec<usize>,
    pub min_shear_velocity_ratio: f64,
    pub compressional_to_shear_ratio: f64,
    pub min_noise_factor: f64, // the noise factor's prior (curves.py's NOISE_BOUNDS)
    pub max_noise_factor: f64,
}

impl Problem {
    fn layers(&self, values: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut shear_velocities = self.shear_velocities.clone();
        for (&index, &layer) in self
            .shear_velocity_indices
            .iter()
            .zip(&self.shear_velocity_layer_indices)
        {
            shear_velocities[layer] = values[index];
        }
        let mut thicknesses = self.thicknesses.clone();
        for (&index, &layer) in self
            .thickness_indices
            .iter()
            .zip(&self.thickness_layer_indices)
        {
            thicknesses[layer] = values[index];
        }
        (thicknesses, shear_velocities)
    }

    fn predict(&self, values: &[f64]) -> Option<Vec<Vec<f64>>> {
        let (thicknesses, shear_velocities) = self.layers(values);
        if !allowed(&shear_velocities, self.min_shear_velocity_ratio) {
            return None;
        }
        predicted_velocities(
            &self.curves,
            &thicknesses,
            &shear_velocities,
            self.compressional_to_shear_ratio,
        )
    }
}

pub struct Settings {
    pub iteration_count: usize,
    pub burn_in_count: usize,
    pub save_every: usize,
    pub chain_count: usize,
}

/// One chain's kept states (on the unit cube, the noise factor last), their curves and fit, and
/// how it moved.
pub struct ChainOut {
    pub unit_values: Vec<f64>,               // kept x dimensions
    pub predicted_velocities: Vec<Vec<f64>>, // per curve: kept x points, by increasing period
    pub rms: Vec<f64>,
    pub accepted: usize,
    pub squared_moves: Vec<f64>, // dimensions
}

pub struct Sampled {
    pub chains: Vec<ChainOut>,
    pub best_unit_values: Vec<f64>,
    pub best_predicted_velocities: Vec<Vec<f64>>,
    pub crossover_probabilities: [f64; CROSSOVERS], // each crossover value's, final
}

/// A model of the priors on the unit cube, its Vs increasing where their bounds allow.
fn prior_draw(problem: &Problem, rng: &mut Random) -> Vec<f64> {
    let mut values: Vec<f64> = problem
        .min_values
        .iter()
        .zip(&problem.max_values)
        .map(|(&min_value, &max_value)| rng.uniform(min_value, max_value))
        .collect();
    if problem.min_shear_velocity_ratio > 0.0 && !problem.shear_velocity_indices.is_empty() {
        let mut sorted: Vec<f64> = problem
            .shear_velocity_indices
            .iter()
            .map(|&i| values[i])
            .collect();
        sorted.sort_by(f64::total_cmp);
        for (&i, value) in problem.shear_velocity_indices.iter().zip(sorted) {
            values[i] = value.clamp(problem.min_values[i], problem.max_values[i]);
        }
    }
    values
        .iter()
        .zip(problem.min_values.iter().zip(&problem.max_values))
        .map(|(value, (min_value, max_value))| {
            (value / min_value).ln() / (max_value / min_value).ln()
        })
        .collect()
}

/// A model of the priors (unit cube) whose modes exist over the curves' periods, and its
/// predicted curves.
fn start(problem: &Problem, rng: &mut Random) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    for _ in 0..10_000 {
        let unit_values = prior_draw(problem, rng);
        let values: Vec<f64> = unit_values
            .iter()
            .zip(problem.min_values.iter().zip(&problem.max_values))
            .map(|(unit_value, (min_value, max_value))| {
                min_value * (max_value / min_value).powf(*unit_value)
            })
            .collect();
        if let Some(predicted) = problem.predict(&values) {
            return Ok((unit_values, predicted));
        }
    }
    Err(
        "No model of the priors has the picked modes over their frequencies, within the Vs ratios \
         allowed: check that each layer's bounds hold the curves."
            .to_string(),
    )
}

/// A move along the line through `state` and an archived state, by the projected difference of
/// two others, and its log acceptance factor (ter Braak and Vrugt 2008); -inf where none is made.
fn snooker(
    state: &[f64],
    archive: &[f64],
    dimension_count: usize,
    rng: &mut Random,
) -> (Vec<f64>, f64) {
    let picks = rng.distinct(archive.len() / dimension_count, 3);
    let row = |i: usize| &archive[picks[i] * dimension_count..(picks[i] + 1) * dimension_count];
    let (anchor, first, second) = (row(0), row(1), row(2));
    let direction: Vec<f64> = state
        .iter()
        .zip(anchor)
        .map(|(value, anchored)| value - anchored)
        .collect();
    let distance = direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if distance < 1e-12 {
        return (state.to_vec(), f64::NEG_INFINITY);
    }
    let along: Vec<f64> = direction.iter().map(|value| value / distance).collect();
    let jump_rate = rng.uniform(1.2, 2.2);
    let projection: f64 = first
        .iter()
        .zip(second)
        .zip(&along)
        .map(|((one, other), unit)| (one - other) * unit)
        .sum();
    let candidate: Vec<f64> = state
        .iter()
        .zip(&along)
        .map(|(value, unit)| value + jump_rate * projection * unit)
        .collect();
    if candidate.iter().any(|&value| !(0.0..=1.0).contains(&value)) {
        // Outside the priors: no reflection, which would bend the line.
        return (state.to_vec(), f64::NEG_INFINITY);
    }
    let distance_after = candidate
        .iter()
        .zip(anchor)
        .map(|(value, anchored)| (value - anchored) * (value - anchored))
        .sum::<f64>()
        .sqrt();
    if distance_after < 1e-12 {
        return (state.to_vec(), f64::NEG_INFINITY);
    }
    (
        candidate,
        (dimension_count as f64 - 1.0) * (distance_after / distance).ln(),
    )
}

/// `unit_values` folded back into the unit cube, as by mirrors at its faces.
fn reflect(unit_values: &mut [f64]) {
    for value in unit_values.iter_mut() {
        let folded = value.rem_euclid(2.0);
        *value = if folded > 1.0 { 2.0 - folded } else { folded };
    }
}

/// The chains together, from models of the priors (DREAM(ZS)).
pub fn sample(problem: &Problem, settings: &Settings, seed: u64) -> Result<Sampled, String> {
    let mut rng = Random::new(seed);
    let parameter_count = problem.min_values.len();
    let dimension_count = parameter_count + 1; // the noise factor last, as its logarithm
    let mut min_logs: Vec<f64> = problem.min_values.iter().map(|value| value.ln()).collect();
    min_logs.push(problem.min_noise_factor.ln());
    let mut max_logs: Vec<f64> = problem.max_values.iter().map(|value| value.ln()).collect();
    max_logs.push(problem.max_noise_factor.ln());
    let spans: Vec<f64> = max_logs
        .iter()
        .zip(&min_logs)
        .map(|(max_log, min_log)| max_log - min_log)
        .collect();
    let point_count = point_count(&problem.curves);
    let chain_count = settings.chain_count;

    // The values of a state on the unit cube, the noise factor's logarithm last.
    let from_unit = |unit_values: &[f64]| -> Vec<f64> {
        (0..dimension_count)
            .map(|i| {
                let log_value = min_logs[i] + unit_values[i] * spans[i];
                if i < parameter_count {
                    log_value.exp()
                } else {
                    log_value
                }
            })
            .collect()
    };
    // The likelihood's logarithm and the priors', uniform in the values (their logarithms'
    // Jacobian) and in the noise factor's logarithm.
    let log_posterior = |misfit_value: f64, unit_values: &[f64]| -> f64 {
        let jacobian: f64 = (0..parameter_count)
            .map(|i| min_logs[i] + unit_values[i] * spans[i])
            .sum();
        let log_noise_factor =
            min_logs[parameter_count] + unit_values[parameter_count] * spans[parameter_count];
        log_likelihood(misfit_value, log_noise_factor, point_count) + jacobian
    };

    // The archive: draws of the priors to begin with, then the chains' states.
    let mut archived_count = (10 * dimension_count).max(100);
    let mut archive: Vec<f64> = Vec::with_capacity(
        (archived_count + chain_count * (settings.iteration_count / ARCHIVE_EVERY + 1))
            * dimension_count,
    );
    for _ in 0..archived_count {
        archive.extend(prior_draw(problem, &mut rng));
        archive.push(rng.random());
    }

    let mut states: Vec<Vec<f64>> = Vec::with_capacity(chain_count);
    let mut misfits: Vec<f64> = Vec::with_capacity(chain_count);
    let mut predictions: Vec<Vec<Vec<f64>>> = Vec::with_capacity(chain_count);
    let mut log_posteriors: Vec<f64> = Vec::with_capacity(chain_count);
    for _ in 0..chain_count {
        let (mut state, predicted) = start(problem, &mut rng)?;
        state.push(1.0); // the noise factor starts at the picks' own
        let value = misfit(&problem.curves, &predicted);
        log_posteriors.push(log_posterior(value, &state));
        states.push(state);
        misfits.push(value);
        predictions.push(predicted);
    }

    let mut best = 0;
    for (chain, value) in misfits.iter().enumerate() {
        if *value < misfits[best] {
            best = chain;
        }
    }
    let mut best_misfit = misfits[best];
    let mut best_state = states[best].clone();
    let mut best_predicted = predictions[best].clone();
    let mut accepted = vec![0_usize; chain_count];
    let mut squared_moves = vec![vec![0.0; dimension_count]; chain_count];
    let mut kept_states: Vec<Vec<f64>> = vec![Vec::new(); chain_count];
    let mut kept_predicted: Vec<Vec<Vec<f64>>> =
        vec![vec![Vec::new(); problem.curves.len()]; chain_count];
    let mut kept_rms: Vec<Vec<f64>> = vec![Vec::new(); chain_count];
    // The crossover values, their probabilities, and each one's squared jumps and uses, which
    // adapt the probabilities during the burn-in.
    let crossovers: [f64; CROSSOVERS] = std::array::from_fn(|i| (i + 1) as f64 / CROSSOVERS as f64);
    let mut crossover_probabilities = [1.0 / CROSSOVERS as f64; CROSSOVERS];
    let mut jumped = [0.0; CROSSOVERS];
    let mut used = [0.0; CROSSOVERS];

    let mut first = 0; // the archive's first state proposals draw from
    let mut middle: Option<usize> = None;
    for iteration in 1..=settings.iteration_count {
        let burning = iteration <= settings.burn_in_count;
        if iteration == settings.burn_in_count / 2 + 1 {
            middle = Some(archived_count);
        }
        if iteration == settings.burn_in_count + 1
            && let Some(middle) = middle
            && archived_count - middle > 4 * PAIRS
        {
            first = middle;
        }
        // The chains' spread, per parameter.
        let spread: Vec<f64> = (0..dimension_count)
            .map(|i| {
                let mean = states.iter().map(|state| state[i]).sum::<f64>() / chain_count as f64;
                let variance = states
                    .iter()
                    .map(|state| (state[i] - mean) * (state[i] - mean))
                    .sum::<f64>()
                    / chain_count as f64;
                variance.sqrt() + 1e-12
            })
            .collect();
        for chain in 0..chain_count {
            let mut crossing: Option<usize> = None;
            let (candidate, factor) = if rng.random() < SNOOKER {
                snooker(
                    &states[chain],
                    &archive[first * dimension_count..archived_count * dimension_count],
                    dimension_count,
                    &mut rng,
                )
            } else {
                let crossover = rng.weighted(&crossover_probabilities);
                crossing = Some(crossover);
                let mut moving: Vec<bool> = (0..dimension_count)
                    .map(|_| rng.random() < crossovers[crossover])
                    .collect();
                if !moving.iter().any(|&moves| moves) {
                    let i = rng.integer(dimension_count);
                    moving[i] = true;
                }
                let moved = moving.iter().filter(|&&moves| moves).count();
                let pairs = 1 + rng.integer(PAIRS);
                let jump = iteration % JUMP_EVERY == 0;
                let jump_rate = if jump {
                    1.0
                } else {
                    2.38 / ((2 * pairs * moved) as f64).sqrt()
                };
                let picks: Vec<usize> = rng
                    .distinct(archived_count - first, 2 * pairs)
                    .into_iter()
                    .map(|pick| first + pick)
                    .collect();
                let difference: Vec<f64> = (0..dimension_count)
                    .map(|i| {
                        let plus: f64 = picks[..pairs]
                            .iter()
                            .map(|&pick| archive[pick * dimension_count + i])
                            .sum();
                        let minus: f64 = picks[pairs..]
                            .iter()
                            .map(|&pick| archive[pick * dimension_count + i])
                            .sum();
                        plus - minus
                    })
                    .collect();
                let scales: Vec<f64> = (0..moved)
                    .map(|_| 1.0 + rng.uniform(-SPREAD, SPREAD))
                    .collect();
                let noise: Vec<f64> = (0..moved).map(|_| rng.normal()).collect();
                let mut candidate = states[chain].clone();
                let mut j = 0;
                for i in 0..dimension_count {
                    if moving[i] {
                        candidate[i] += jump_rate * scales[j] * difference[i] + JITTER * noise[j];
                        j += 1;
                    }
                }
                reflect(&mut candidate);
                (candidate, 0.0)
            };

            // A snooker that made no move is rejected whatever its fit: its curves are spared.
            let mut accept = false;
            let mut moved_to: Option<(Vec<Vec<f64>>, f64, f64)> = None;
            if factor > f64::NEG_INFINITY {
                let values = from_unit(&candidate);
                if let Some(predicted) = problem.predict(&values[..parameter_count]) {
                    let value = misfit(&problem.curves, &predicted);
                    let posterior = log_posterior(value, &candidate);
                    accept =
                        (rng.random() + 1e-300).ln() < posterior - log_posteriors[chain] + factor;
                    moved_to = Some((predicted, value, posterior));
                }
            }
            if let Some(crossover) = crossing
                && burning
            {
                used[crossover] += 1.0;
                if accept {
                    jumped[crossover] += candidate
                        .iter()
                        .zip(&states[chain])
                        .zip(&spread)
                        .map(|((new, old), scale)| ((new - old) / scale) * ((new - old) / scale))
                        .sum::<f64>();
                }
            }
            if accept && let Some((predicted, value, posterior)) = moved_to {
                for ((total, new), old) in squared_moves[chain]
                    .iter_mut()
                    .zip(&candidate)
                    .zip(&states[chain])
                {
                    *total += (new - old) * (new - old);
                }
                accepted[chain] += 1;
                if value < best_misfit {
                    best_misfit = value;
                    best_state = candidate.clone();
                    best_predicted = predicted.clone();
                }
                states[chain] = candidate;
                misfits[chain] = value;
                predictions[chain] = predicted;
                log_posteriors[chain] = posterior;
            }
            if !burning && (iteration - settings.burn_in_count) % settings.save_every == 0 {
                kept_states[chain].extend_from_slice(&states[chain]);
                for (curve, velocities) in kept_predicted[chain].iter_mut().zip(&predictions[chain])
                {
                    curve.extend_from_slice(velocities);
                }
                kept_rms[chain].push(rms(&problem.curves, &predictions[chain]));
            }
        }
        if burning && iteration % 10 == 0 && used.iter().all(|&count| count > 0.0) {
            // The crossover values that move the chains furthest per use, more often.
            let rates: [f64; CROSSOVERS] = std::array::from_fn(|i| jumped[i] / used[i]);
            let total: f64 = rates.iter().sum();
            if total > 0.0 {
                for (probability, rate) in crossover_probabilities.iter_mut().zip(rates) {
                    *probability = (rate / total).max(0.05);
                }
                let sum: f64 = crossover_probabilities.iter().sum();
                for probability in &mut crossover_probabilities {
                    *probability /= sum;
                }
            }
        }
        if iteration % ARCHIVE_EVERY == 0 {
            for state in &states {
                archive.extend_from_slice(state);
                archived_count += 1;
            }
        }
    }

    let chains = (0..chain_count)
        .map(|chain| ChainOut {
            unit_values: std::mem::take(&mut kept_states[chain]),
            predicted_velocities: std::mem::take(&mut kept_predicted[chain]),
            rms: std::mem::take(&mut kept_rms[chain]),
            accepted: accepted[chain],
            squared_moves: squared_moves[chain].clone(),
        })
        .collect();
    Ok(Sampled {
        chains,
        best_unit_values: best_state,
        best_predicted_velocities: best_predicted,
        crossover_probabilities,
    })
}
