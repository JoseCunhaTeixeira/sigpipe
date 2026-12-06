//! sigpipe-core: sigpipe's compiled core. Rayleigh- and Love-wave dispersion curves of layered
//! models, their phase and group velocities and each mode's eigenfunctions, the seismic
//! inversion's two samplers, and the phase-shift transform's sum, for sigpipe's Python modules
//! (data.py, forward.py, transdimensional.py, dream.py, phase_shift.py). The dispersion functions
//! take and give SI units (m, m/s and kg/m³, periods in s), converted here to CPS's km, km/s and
//! g/cm³, in which the computations run. Every function releases the GIL while it computes.

mod data;
mod dream;
mod eigen;
mod phase_shift;
mod rng;
mod surf96;
mod thin_layers;
mod transdimensional;

use numpy::ndarray::Array2;
use numpy::{
    AllowTypeChange, Complex32, Complex64, IntoPyArray, PyArray1, PyArray2, PyArrayLike1,
    PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

create_exception!(
    sigpipe_core,
    DispersionError,
    PyException,
    "The fundamental mode of a layered model was not found over the periods asked."
);

/// A float array as the dispersion functions take it: any array numpy makes float64 values of
/// (a list, a float32 array, a strided view).
type Floats<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;

/// An SI value (m, m/s, kg/m³) per its value in CPS's units (km, km/s, g/cm³).
const SI_PER_CPS: f64 = 1_000.0;

fn wave_of(wave_type: &str) -> PyResult<surf96::Wave> {
    match wave_type {
        "rayleigh" => Ok(surf96::Wave::Rayleigh),
        "love" => Ok(surf96::Wave::Love),
        _ => Err(PyValueError::new_err(format!(
            "wave_type must be 'rayleigh' or 'love', not {wave_type:?}"
        ))),
    }
}

/// What a curve's velocities are.
#[derive(Clone, Copy)]
enum VelocityType {
    Phase,
    Group,
}

fn velocity_type_of(velocity_type: &str) -> PyResult<VelocityType> {
    match velocity_type {
        "phase" => Ok(VelocityType::Phase),
        "group" => Ok(VelocityType::Group),
        _ => Err(PyValueError::new_err(format!(
            "velocity_type must be 'phase' or 'group', not {velocity_type:?}"
        ))),
    }
}

/// The velocities of `velocity_type` at the periods `t`: `phase`'s (km/s, a row a mode, 0 where a
/// mode does not exist, at any periods asked), or the group velocities computed from them
/// (`surf96::group_velocities`).
fn velocities_of(
    velocity_type: VelocityType,
    t: &[f64],
    phase: impl Fn(&[f64]) -> Vec<Vec<f64>>,
) -> Vec<Vec<f64>> {
    match velocity_type {
        VelocityType::Phase => phase(t),
        VelocityType::Group => surf96::group_velocities(t, phase),
    }
}

/// A count's step `velocity_step` (m/s) in km/s, if it is positive and finite; else a ValueError.
fn step_of(velocity_step: f64) -> PyResult<f64> {
    if velocity_step > 0.0 && velocity_step.is_finite() {
        Ok(velocity_step / SI_PER_CPS)
    } else {
        Err(PyValueError::new_err(format!(
            "velocity_step must be positive and finite, not {velocity_step}"
        )))
    }
}

/// The periods (s), if they are positive and finite, and sorted where `increasing`; else a
/// ValueError.
fn periods_of(periods: &Floats, increasing: bool) -> PyResult<Vec<f64>> {
    let t = periods.as_array().to_vec();
    if !t.iter().all(|&p| p > 0.0 && p.is_finite()) {
        return Err(PyValueError::new_err(
            "the periods must be positive and finite",
        ));
    }
    if increasing && t.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err(PyValueError::new_err(
            "the periods must be sorted, increasing",
        ));
    }
    Ok(t)
}

/// A dispersion curve as phase_dispersion returns it: the periods (s) and phase velocities (m/s).
type Dispersion<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// A curve as the Python side sends it: its mode (0: the fundamental), then its periods (s,
/// increasing), picked velocities and their uncertainties (m/s).
type CurveArgs<'py> = (
    usize,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);

fn curves_from(curves: &[CurveArgs]) -> PyResult<Vec<data::Curve>> {
    curves
        .iter()
        .map(|(mode, periods, observed, sigma)| {
            let curve = data::Curve {
                mode: *mode,
                periods: periods.as_slice()?.to_vec(),
                observed: observed.as_slice()?.to_vec(),
                sigma: sigma.as_slice()?.to_vec(),
            };
            if curve.periods.is_empty()
                || curve.periods.len() != curve.observed.len()
                || curve.sigma.len() != curve.observed.len()
            {
                return Err(PyValueError::new_err(
                    "a curve's periods, velocities and uncertainties must be as many, at least one",
                ));
            }
            Ok(curve)
        })
        .collect()
}

fn matrix<'py>(
    py: Python<'py>,
    rows: usize,
    columns: usize,
    values: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Array2::from_shape_vec((rows, columns), values)
        .map(|array| array.into_pyarray(py))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// The layers in CPS's units, from their `thicknesses` (m; the last layer a half-space, its own
/// ignored), `compressional_velocities` and `shear_velocities` (m/s) and `densities` (kg/m³), top
/// down: as many of each, one at least; else a ValueError.
fn layers_of(
    thicknesses: &Floats,
    compressional_velocities: &Floats,
    shear_velocities: &Floats,
    densities: &Floats,
) -> PyResult<[Vec<f64>; 4]> {
    let layers = [
        thicknesses,
        compressional_velocities,
        shear_velocities,
        densities,
    ]
    .map(|column| {
        let values = column.as_array();
        values
            .iter()
            .map(|&value| value / SI_PER_CPS)
            .collect::<Vec<f64>>()
    });
    let count = layers[0].len();
    if count == 0 || layers.iter().any(|values| values.len() != count) {
        return Err(PyValueError::new_err(
            "the layers' thicknesses, velocities and densities must be as many, at least one",
        ));
    }
    Ok(layers)
}

/// `curves` (km/s, a row a mode, 0 where a mode does not exist) as `rows` x `columns` in m/s, NaN
/// where a mode does not exist.
fn curves_out(
    py: Python<'_>,
    curves: Vec<Vec<f64>>,
    columns: usize,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let rows = curves.len();
    let values = curves
        .into_iter()
        .flatten()
        .map(|v| if v > 0.0 { v * SI_PER_CPS } else { f64::NAN })
        .collect();
    matrix(py, rows, columns, values)
}

/// The velocities (m/s) of `wave_type`'s modes 0 to `max_mode` (0: the fundamental) of
/// `velocity_type` at `periods` (s, positive, in any order) of the layered model (`thicknesses` in
/// m, the last layer a half-space; `compressional_velocities` and `shear_velocities` in m/s;
/// `densities` in kg/m³; top down): (max_mode + 1) x periods, NaN where a mode does not exist.
/// Each period's roots are counted up from the bottom by steps of `velocity_step` (m/s, positive
/// and finite; a step below TOLERANCE times the fastest shear velocity is taken as that), closer
/// where modes crowd, and of FINE_VELOCITY_STEP where roots may hide, root n being mode n: a
/// velocity is the same whichever periods are asked with it, and both roots are counted where a
/// mode's branch folds back. A group velocity is computed from the phase velocities at two
/// periods about its own (GROUP_PERIOD_STEP), NaN where either lacks the mode. The periods are
/// dealt to `thread_count` threads in turn (1 or more), the same bits whatever their number: for
/// a caller that does not already keep every core busy (the inversions' chains do).
#[pyfunction]
#[pyo3(signature = (
    periods, thicknesses, compressional_velocities, shear_velocities, densities, max_mode, *,
    wave_type, velocity_type, velocity_step=5.0, thread_count=1,
))]
#[allow(clippy::too_many_arguments)]
fn mode_curves<'py>(
    py: Python<'py>,
    periods: Floats<'py>,
    thicknesses: Floats<'py>,
    compressional_velocities: Floats<'py>,
    shear_velocities: Floats<'py>,
    densities: Floats<'py>,
    max_mode: usize,
    wave_type: &str,
    velocity_type: &str,
    velocity_step: f64,
    thread_count: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let t = periods_of(&periods, false)?;
    if thread_count == 0 {
        return Err(PyValueError::new_err("thread_count must be 1 or more"));
    }
    let (wave, velocity_type) = (wave_of(wave_type)?, velocity_type_of(velocity_type)?);
    let dc = step_of(velocity_step)?;
    let [d, a, b, r] = layers_of(
        &thicknesses,
        &compressional_velocities,
        &shear_velocities,
        &densities,
    )?;
    let curves = py.detach(|| {
        velocities_of(velocity_type, &t, |t| {
            surf96::mode_curves_on(thread_count, t, &d, &a, &b, &r, max_mode, wave, dc)
        })
    });
    curves_out(py, curves, t.len())
}

/// `mode_curves`' velocities at `periods` (s, increasing), the samplers' forward model: each root
/// located from those at the period before (`velocity_step` the step of the scans it falls back
/// on, m/s): `mode_curves`' below the half-space's shear velocity but where a Rayleigh mode's
/// branch folds back among them (a high Vp/Vs with a deep drop of the shear velocity), and a
/// higher mode's possibly not at or above a slower half-space's. Raises ValueError where the
/// periods do not increase.
#[pyfunction]
#[pyo3(signature = (
    periods, thicknesses, compressional_velocities, shear_velocities, densities, max_mode, *,
    wave_type, velocity_type, velocity_step=5.0,
))]
#[allow(clippy::too_many_arguments)]
fn located_curves<'py>(
    py: Python<'py>,
    periods: Floats<'py>,
    thicknesses: Floats<'py>,
    compressional_velocities: Floats<'py>,
    shear_velocities: Floats<'py>,
    densities: Floats<'py>,
    max_mode: usize,
    wave_type: &str,
    velocity_type: &str,
    velocity_step: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let t = periods_of(&periods, true)?;
    let (wave, velocity_type) = (wave_of(wave_type)?, velocity_type_of(velocity_type)?);
    let dc = step_of(velocity_step)?;
    let [d, a, b, r] = layers_of(
        &thicknesses,
        &compressional_velocities,
        &shear_velocities,
        &densities,
    )?;
    let curves = py.detach(|| {
        velocities_of(velocity_type, &t, |t| {
            surf96::located_curves(t, &d, &a, &b, &r, max_mode, wave, dc)
        })
    });
    curves_out(py, curves, t.len())
}

/// The dispersion curve of `wave_type`'s mode `mode` (0: the fundamental) over `periods` (s,
/// increasing) of the layered model: the periods where the mode exists and its phase velocities
/// there (m/s), `mode_curves`' (`velocity_step` its step, m/s). Raises DispersionError where the
/// fundamental mode is missing at a period.
#[pyfunction]
#[pyo3(signature = (
    periods, thicknesses, compressional_velocities, shear_velocities, densities, mode, *,
    wave_type, velocity_step=5.0,
))]
#[allow(clippy::too_many_arguments)]
fn phase_dispersion<'py>(
    py: Python<'py>,
    periods: Floats<'py>,
    thicknesses: Floats<'py>,
    compressional_velocities: Floats<'py>,
    shear_velocities: Floats<'py>,
    densities: Floats<'py>,
    mode: usize,
    wave_type: &str,
    velocity_step: f64,
) -> PyResult<Dispersion<'py>> {
    let t = periods_of(&periods, true)?;
    let wave = wave_of(wave_type)?;
    let dc = step_of(velocity_step)?;
    let [d, a, b, r] = layers_of(
        &thicknesses,
        &compressional_velocities,
        &shear_velocities,
        &densities,
    )?;
    let c = py
        .detach(|| surf96::phase_velocities(&t, &d, &a, &b, &r, mode, wave, dc))
        .map_err(|_| DispersionError::new_err("the fundamental mode was not found"))?;
    let (found, velocities): (Vec<f64>, Vec<f64>) = t
        .iter()
        .zip(&c)
        .filter(|&(_, &v)| v > 0.0)
        .map(|(&p, &v)| (p, v * SI_PER_CPS))
        .unzip();
    Ok((found.into_pyarray(py), velocities.into_pyarray(py)))
}

/// `wave_type`'s period equation at `phase_velocity` (m/s) and `period` (s) of the layered model
/// (in CPS's units): a check of the roots found.
#[pyfunction]
#[pyo3(signature = (
    period, phase_velocity, thicknesses, compressional_velocities, shear_velocities, densities, *,
    wave_type,
))]
fn period_equation<'py>(
    period: f64,
    phase_velocity: f64,
    thicknesses: Floats<'py>,
    compressional_velocities: Floats<'py>,
    shear_velocities: Floats<'py>,
    densities: Floats<'py>,
    wave_type: &str,
) -> PyResult<f64> {
    let [d, a, b, r] = layers_of(
        &thicknesses,
        &compressional_velocities,
        &shear_velocities,
        &densities,
    )?;
    let c = phase_velocity / SI_PER_CPS;
    Ok(surf96::period_equation(
        wave_of(wave_type)?,
        period,
        c,
        &d,
        &a,
        &b,
        &r,
    ))
}

/// The layers the thin-layer method and the eigenfunctions take, checked: solid (no shear velocity
/// of 0, a fluid's), their thicknesses above the half-space, shear velocities and densities
/// positive, their compressional velocities above the shear velocities for Rayleigh waves, all
/// finite.
fn check_solid_layers([d, a, b, rho]: &[Vec<f64>; 4], wave: surf96::Wave) -> PyResult<()> {
    if let Some(layer) = b.iter().position(|&v| v == 0.0) {
        return Err(PyValueError::new_err(format!(
            "the layers must be solid: shear_velocities[{layer}] is 0 (a fluid's)"
        )));
    }
    let positive = |values: &[f64]| values.iter().all(|&v| v > 0.0 && v.is_finite());
    if !positive(&d[..d.len() - 1]) || !positive(rho) || !positive(b) {
        return Err(PyValueError::new_err(
            "the layers' thicknesses, shear velocities and densities must be positive and finite",
        ));
    }
    let solid = a
        .iter()
        .zip(b)
        .all(|(&p, &s)| p.is_finite() && (wave == surf96::Wave::Love || p > s));
    if !solid {
        return Err(PyValueError::new_err(
            "the compressional velocities must be finite, and above the shear velocities for \
             Rayleigh waves",
        ));
    }
    Ok(())
}

/// The velocities (m/s) of `wave_type`'s modes 0 to `max_mode` (0: the fundamental) of
/// `velocity_type` at `periods` (s, positive, in any order) of the layered model, as `mode_curves`
/// takes it, by the thin-layer method, to the relative error `accuracy` (0 to 0.01): (max_mode +
/// 1) x periods, NaN where the method does not resolve a mode: at or above
/// THIN_LAYER_SHEAR_VELOCITY_FRACTION of the half-space's shear velocity, and from where the final
/// cut's factorisations show the count falling as c rises (a branch running backward, its group
/// velocity negative); a backward branch they do not show shifts the numbering above it by two,
/// and mode 0's own makes mode 0 the root above the pair, where `mode_curves` counts both. A group
/// velocity as `mode_curves` computes it, from the method's phase velocities. Every mode at once,
/// with no root search: a check of `mode_curves`.
#[pyfunction]
#[pyo3(signature = (
    periods, thicknesses, compressional_velocities, shear_velocities, densities, max_mode, *,
    wave_type, velocity_type, accuracy=1e-4,
))]
#[allow(clippy::too_many_arguments)]
fn thin_layer_curves<'py>(
    py: Python<'py>,
    periods: Floats<'py>,
    thicknesses: Floats<'py>,
    compressional_velocities: Floats<'py>,
    shear_velocities: Floats<'py>,
    densities: Floats<'py>,
    max_mode: usize,
    wave_type: &str,
    velocity_type: &str,
    accuracy: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let t = periods_of(&periods, false)?;
    let (wave, velocity_type) = (wave_of(wave_type)?, velocity_type_of(velocity_type)?);
    let layers = layers_of(
        &thicknesses,
        &compressional_velocities,
        &shear_velocities,
        &densities,
    )?;
    check_solid_layers(&layers, wave)?;
    if !(accuracy > 0.0 && accuracy <= 0.01) {
        return Err(PyValueError::new_err(format!(
            "the accuracy must be in (0, 0.01], not {accuracy}"
        )));
    }
    let [d, a, b, r] = layers;
    let curves = py.detach(|| {
        velocities_of(velocity_type, &t, |t| {
            thin_layers::thin_layer_curves(t, &d, &a, &b, &r, max_mode, wave, accuracy)
        })
    });
    curves_out(py, curves, t.len())
}

/// One reversible-jump chain and its hotter copies (transdimensional.py's run_chain), from the
/// curves, the priors and the settings: its kept models, counts and steps, in a dict.
#[pyfunction]
#[pyo3(signature = (
    curves, vs_bounds, depth_bounds, max_layers, least_ratio, vp_vs, noise_bounds, thinnest,
    n_iterations, n_burnin, save_every, temperatures, hottest, seed,
))]
#[allow(clippy::too_many_arguments)]
fn transdimensional_chain<'py>(
    py: Python<'py>,
    curves: Vec<CurveArgs<'py>>,
    vs_bounds: (f64, f64),
    depth_bounds: (f64, f64),
    max_layers: usize,
    least_ratio: f64,
    vp_vs: f64,
    noise_bounds: (f64, f64),
    thinnest: f64,
    n_iterations: usize,
    n_burnin: usize,
    save_every: usize,
    temperatures: usize,
    hottest: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    if max_layers < 1 || save_every < 1 {
        return Err(PyValueError::new_err(
            "max_layers and save_every must be at least 1",
        ));
    }
    let space = transdimensional::Space {
        curves: curves_from(&curves)?,
        vs_bounds,
        depth_bounds,
        max_layers,
        least_ratio,
        vp_vs,
        noise_bounds,
        thinnest,
    };
    let settings = transdimensional::Settings {
        n_iterations,
        n_burnin,
        save_every,
        temperatures,
        hottest,
    };
    let chain = py
        .detach(|| transdimensional::run_chain(&space, &settings, seed))
        .map_err(PyValueError::new_err)?;

    let count = chain.layers.len();
    let out = PyDict::new(py);
    let layers: Vec<i64> = chain.layers.iter().map(|&k| k as i64).collect();
    out.set_item("layers", layers.into_pyarray(py))?;
    out.set_item("depths", matrix(py, count, max_layers - 1, chain.depths)?)?;
    out.set_item("vs", matrix(py, count, max_layers, chain.vs)?)?;
    out.set_item("noise", chain.noise.into_pyarray(py))?;
    let predicted = PyList::empty(py);
    for (curve, values) in space.curves.iter().zip(chain.predicted) {
        predicted.append(matrix(py, count, curve.periods.len(), values)?)?;
    }
    out.set_item("predicted", predicted)?;
    out.set_item("rms", chain.rms.into_pyarray(py))?;
    let (proposed, accepted) = (PyDict::new(py), PyDict::new(py));
    for (i, name) in transdimensional::MOVE_NAMES.iter().enumerate() {
        proposed.set_item(name, chain.proposed[i])?;
        accepted.set_item(name, chain.accepted[i])?;
    }
    out.set_item("proposed", proposed)?;
    out.set_item("accepted", accepted)?;
    out.set_item("swaps", chain.swaps)?;
    let steps = PyDict::new(py);
    steps.set_item("interface", chain.steps.interface)?;
    steps.set_item("vs", chain.steps.vs)?;
    steps.set_item("noise", chain.steps.noise)?;
    steps.set_item("shift", chain.steps.shift)?;
    steps.set_item("stretch", chain.steps.stretch)?;
    out.set_item("steps", steps)?;
    out.set_item("best_depths", chain.best_depths.into_pyarray(py))?;
    out.set_item("best_vs", chain.best_vs.into_pyarray(py))?;
    out.set_item("best_misfit", chain.best_misfit)?;
    Ok(out)
}

/// The fixed layering's chains together by DREAM(ZS) (dream.py's sample), from the curves, the
/// sampled parameters' bounds, where each value goes in the layers, and the settings: each
/// chain's kept states (unit cube, the noise factor last), curves, fit and moves, in a dict.
#[pyfunction]
#[pyo3(signature = (
    curves, low, high, vs_template, thickness_template, vs_from, vs_to, thickness_from,
    thickness_to, vs_index, least_ratio, vp_vs, noise_bounds, n_iterations, n_burnin, save_every,
    n_chains, seed,
))]
#[allow(clippy::too_many_arguments)]
fn dream_chains<'py>(
    py: Python<'py>,
    curves: Vec<CurveArgs<'py>>,
    low: Vec<f64>,
    high: Vec<f64>,
    vs_template: Vec<f64>,
    thickness_template: Vec<f64>,
    vs_from: Vec<usize>,
    vs_to: Vec<usize>,
    thickness_from: Vec<usize>,
    thickness_to: Vec<usize>,
    vs_index: Vec<usize>,
    least_ratio: f64,
    vp_vs: f64,
    noise_bounds: (f64, f64),
    n_iterations: usize,
    n_burnin: usize,
    save_every: usize,
    n_chains: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let names = low.len();
    let layers = vs_template.len();
    let places_fit = |from: &[usize], to: &[usize]| {
        from.len() == to.len() && from.iter().all(|&i| i < names) && to.iter().all(|&i| i < layers)
    };
    if names == 0
        || high.len() != names
        || thickness_template.len() != layers
        || !places_fit(&vs_from, &vs_to)
        || !places_fit(&thickness_from, &thickness_to)
        || vs_index.iter().any(|&i| i >= names)
        || n_chains < 1
        || save_every < 1
    {
        return Err(PyValueError::new_err(
            "the sampled parameters' bounds, their places in the layers or the settings disagree",
        ));
    }
    let problem = dream::Problem {
        curves: curves_from(&curves)?,
        low,
        high,
        vs_template,
        thickness_template,
        vs_from,
        vs_to,
        thickness_from,
        thickness_to,
        vs_index,
        vp_vs,
        least_ratio,
        noise_bounds,
    };
    let settings = dream::Settings {
        n_iterations,
        n_burnin,
        save_every,
        n_chains,
    };
    let sampled = py
        .detach(|| dream::sample(&problem, &settings, seed))
        .map_err(PyValueError::new_err)?;

    let dims = names + 1;
    let out = PyDict::new(py);
    let chains = PyList::empty(py);
    for chain in sampled.chains {
        let count = chain.rms.len();
        let one = PyDict::new(py);
        one.set_item("units", matrix(py, count, dims, chain.units)?)?;
        let predicted = PyList::empty(py);
        for (curve, values) in problem.curves.iter().zip(chain.predicted) {
            predicted.append(matrix(py, count, curve.periods.len(), values)?)?;
        }
        one.set_item("predicted", predicted)?;
        one.set_item("rms", chain.rms.into_pyarray(py))?;
        one.set_item("accepted", chain.accepted)?;
        one.set_item("squared_moves", chain.squared_moves.into_pyarray(py))?;
        chains.append(one)?;
    }
    out.set_item("chains", chains)?;
    out.set_item("best_unit", sampled.best_unit.into_pyarray(py))?;
    let best = PyList::empty(py);
    for values in sampled.best_predicted {
        best.append(values.into_pyarray(py))?;
    }
    out.set_item("best_predicted", best)?;
    out.set_item("crossover", sampled.crossover.to_vec())?;
    Ok(out)
}

/// `wave_type`'s mode `mode` (0: the fundamental) at `period` (s) of the layered model, as
/// `mode_curves` takes it, every layer solid: its phase velocity (m/s, `mode_curves`' at step
/// `velocity_step`, refined to the float) and its eigenfunctions at each layer's top, layers x columns, the
/// displacements then the stresses: Rayleigh waves' horizontal and vertical displacements and
/// vertical and horizontal stresses, Love waves' displacement and stress, for a displacement of
/// 1 m at the surface (the vertical one for Rayleigh waves), the stresses in Pa. None where the
/// mode does not exist at the period, or not below the half-space's shear velocity.
#[pyfunction]
#[pyo3(signature = (
    period, thicknesses, compressional_velocities, shear_velocities, densities, mode, *,
    wave_type, velocity_step=5.0,
))]
#[allow(clippy::too_many_arguments)]
fn eigenfunctions<'py>(
    py: Python<'py>,
    period: f64,
    thicknesses: Floats<'py>,
    compressional_velocities: Floats<'py>,
    shear_velocities: Floats<'py>,
    densities: Floats<'py>,
    mode: usize,
    wave_type: &str,
    velocity_step: f64,
) -> PyResult<Option<(f64, Bound<'py, PyArray2<f64>>)>> {
    if !(period > 0.0 && period.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "the period must be positive and finite, not {period}"
        )));
    }
    let wave = wave_of(wave_type)?;
    let dc = step_of(velocity_step)?;
    let layers = layers_of(
        &thicknesses,
        &compressional_velocities,
        &shear_velocities,
        &densities,
    )?;
    check_solid_layers(&layers, wave)?;
    let [d, a, b, r] = layers;
    let found = py.detach(|| eigen::eigenfunctions(period, &d, &a, &b, &r, mode, wave, dc));
    let Some((c, rows)) = found else {
        return Ok(None);
    };
    let (layer_count, column_count) = (rows.len(), rows[0].len());
    // The stresses from CPS's units, for a surface displacement of 1 km, to Pa for one of 1 m.
    let values = rows
        .into_iter()
        .flat_map(|row| {
            row.into_iter().enumerate().map(move |(column, value)| {
                if column < column_count / 2 {
                    value
                } else {
                    value * SI_PER_CPS * SI_PER_CPS
                }
            })
        })
        .collect::<Vec<f64>>();
    Ok(Some((
        c * SI_PER_CPS,
        matrix(py, layer_count, column_count, values)?,
    )))
}

/// The phase-shift sum on a regular grid of offsets (`first_offset` + s `receiver_spacing`, m),
/// by Horner's rule: `spectra` is steps x frequencies, each step's normalized spectra summed; the
/// image's magnitudes at `frequencies` (Hz) and `velocities` (m/s), frequencies x velocities.
#[pyfunction]
fn phase_shift_on_grid<'py>(
    py: Python<'py>,
    spectra: PyReadonlyArray2<'py, Complex64>,
    frequencies: Floats<'py>,
    velocities: Floats<'py>,
    first_offset: f64,
    receiver_spacing: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (steps, columns) = (spectra.shape()[0], spectra.shape()[1]);
    let (s, f, v) = (
        spectra.as_slice()?,
        frequencies.as_array().to_vec(),
        velocities.as_array().to_vec(),
    );
    if steps == 0 || columns != f.len() {
        return Err(PyValueError::new_err(
            "spectra must be steps x frequencies, a step at least",
        ));
    }
    let out = py.detach(|| phase_shift::on_grid(s, steps, &f, &v, first_offset, receiver_spacing));
    matrix(py, f.len(), v.len(), out)
}

/// The phase-shift sum at any `offsets` (m), directly: `spectra` is traces x frequencies, each
/// trace's normalized spectrum; the image's magnitudes at `frequencies` (Hz) and `velocities`
/// (m/s), frequencies x velocities.
#[pyfunction]
fn phase_shift_at_offsets<'py>(
    py: Python<'py>,
    spectra: PyReadonlyArray2<'py, Complex32>,
    frequencies: Floats<'py>,
    velocities: Floats<'py>,
    offsets: Floats<'py>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (traces, columns) = (spectra.shape()[0], spectra.shape()[1]);
    let (s, f, v, o) = (
        spectra.as_slice()?,
        frequencies.as_array().to_vec(),
        velocities.as_array().to_vec(),
        offsets.as_array().to_vec(),
    );
    if traces != o.len() || columns != f.len() {
        return Err(PyValueError::new_err(
            "spectra must be traces x frequencies, an offset a trace",
        ));
    }
    let out = py.detach(|| phase_shift::at_offsets(s, &f, &v, &o));
    matrix(py, f.len(), v.len(), out)
}

#[pymodule]
fn sigpipe_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("TOLERANCE", surf96::TOLERANCE)?;
    m.add("FINE_VELOCITY_STEP", surf96::FINE_DC_KM_S * SI_PER_CPS)?;
    m.add("GROUP_PERIOD_STEP", surf96::GROUP_PERIOD_STEP)?;
    m.add(
        "THIN_LAYER_SHEAR_VELOCITY_FRACTION",
        thin_layers::SHEAR_VELOCITY_FRACTION,
    )?;
    m.add("DispersionError", m.py().get_type::<DispersionError>())?;
    m.add_function(wrap_pyfunction!(mode_curves, m)?)?;
    m.add_function(wrap_pyfunction!(located_curves, m)?)?;
    m.add_function(wrap_pyfunction!(phase_dispersion, m)?)?;
    m.add_function(wrap_pyfunction!(period_equation, m)?)?;
    m.add_function(wrap_pyfunction!(thin_layer_curves, m)?)?;
    m.add_function(wrap_pyfunction!(eigenfunctions, m)?)?;
    m.add_function(wrap_pyfunction!(transdimensional_chain, m)?)?;
    m.add_function(wrap_pyfunction!(dream_chains, m)?)?;
    m.add_function(wrap_pyfunction!(phase_shift_on_grid, m)?)?;
    m.add_function(wrap_pyfunction!(phase_shift_at_offsets, m)?)?;
    Ok(())
}
