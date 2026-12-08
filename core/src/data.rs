//! What both samplers share (sigpipe's data.py): the picked curves, the forward model on a
//! layered model in m and m/s, and the likelihood with its noise factor.

use crate::surf96::{VelocityType, Wave, located_curves, velocities_of};

/// The phase-velocity increment of the roots' bracketing, km/s, as in sigpipe's other forward
/// models.
pub const DC_KM_S: f64 = 0.005;
/// The half-space's thickness given to the forward model, which treats the last layer as a
/// half-space whatever its thickness (data.py's HALF_SPACE_M).
pub const HALF_SPACE_M: f64 = 1_000.0;
/// The density every layer of a column whose densities are not known is given (kg/m³): the
/// curves depend on the layers' densities' ratios alone, so on no value of this one. It is no
/// density a column is said to have.
pub const EQUAL_DENSITY_KG_PER_M3: f64 = 1_000.0;

/// A picked curve by increasing period, as the samplers take it: mode `mode` (0: the
/// fundamental) of its wave, its phase or group velocities.
pub struct Curve {
    pub wave_type: Wave,
    pub velocity_type: VelocityType,
    pub mode: usize,
    pub periods: Vec<f64>,       // s, increasing
    pub velocities: Vec<f64>,    // m/s
    pub velocity_stds: Vec<f64>, // m/s, before the noise factor
}

pub fn point_count(curves: &[Curve]) -> usize {
    curves.iter().map(|curve| curve.velocities.len()).sum()
}

/// Each curve's velocities (m/s, by increasing period) for the layered model (`thicknesses` in
/// m, the last layer a half-space; `shear_velocities` in m/s; top down): its wave's mode, its phase
/// velocities or its group velocities from the phase velocities at two periods about each
/// (`group_velocities`); None where its mode or mode 0 does not exist over its periods (over the
/// two about each, for group velocities). Vp follows Vs by `compressional_to_shear_ratio`, and
/// the densities, which a curve does not tell, are every layer's EQUAL_DENSITY_KG_PER_M3; the
/// roots are `located_curves`', located
/// from the period before: the count's below the half-space's Vs at a low ratio such as the
/// inversion's 1.77 (a high one with a deep Vs drop folds Rayleigh branches back, a pair they can
/// skip).
pub fn predicted_velocities(
    curves: &[Curve],
    thicknesses: &[f64],
    shear_velocities: &[f64],
    compressional_to_shear_ratio: f64,
) -> Option<Vec<Vec<f64>>> {
    let compressional_velocities: Vec<f64> = shear_velocities
        .iter()
        .map(|velocity| velocity * compressional_to_shear_ratio)
        .collect();
    let densities = vec![EQUAL_DENSITY_KG_PER_M3; shear_velocities.len()];
    // The layers in CPS's units (km, km/s, g/cm3), as the period equation takes them.
    let [
        thicknesses,
        compressional_velocities,
        shear_velocities,
        densities,
    ] = [
        thicknesses,
        &compressional_velocities,
        shear_velocities,
        &densities,
    ]
    .map(|values| {
        values
            .iter()
            .map(|value| value / 1_000.0)
            .collect::<Vec<f64>>()
    });
    curves
        .iter()
        .map(|curve| {
            let rows = velocities_of(curve.velocity_type, &curve.periods, |periods| {
                located_curves(
                    periods,
                    &thicknesses,
                    &compressional_velocities,
                    &shear_velocities,
                    &densities,
                    curve.mode,
                    curve.wave_type,
                    DC_KM_S,
                )
            });
            let exists = |row: &[f64]| row.iter().all(|&value| value > 0.0);
            (exists(&rows[0]) && exists(&rows[curve.mode])).then(|| {
                rows[curve.mode]
                    .iter()
                    .map(|value| value * 1_000.0)
                    .collect()
            })
        })
        .collect()
}

/// The sum of the squared residuals, each in its pick's uncertainty.
pub fn misfit(curves: &[Curve], predicted: &[Vec<f64>]) -> f64 {
    let mut total = 0.0;
    for (curve, velocities) in curves.iter().zip(predicted) {
        for ((picked, velocity_std), velocity) in curve
            .velocities
            .iter()
            .zip(&curve.velocity_stds)
            .zip(velocities)
        {
            let residual = (picked - velocity) / velocity_std;
            total += residual * residual;
        }
    }
    total
}

/// The residuals' root mean square, m/s.
pub fn rms(curves: &[Curve], predicted: &[Vec<f64>]) -> f64 {
    let mut squares = 0.0;
    for (curve, velocities) in curves.iter().zip(predicted) {
        for (picked, velocity) in curve.velocities.iter().zip(velocities) {
            squares += (picked - velocity) * (picked - velocity);
        }
    }
    (squares / point_count(curves) as f64).sqrt()
}

/// The likelihood's logarithm with the picks' uncertainties scaled by exp(`log_noise_factor`) (its
/// constant left out).
pub fn log_likelihood(misfit_value: f64, log_noise_factor: f64, point_count: usize) -> f64 {
    -(point_count as f64) * log_noise_factor - misfit_value / (2.0 * (2.0 * log_noise_factor).exp())
}

/// Whether no layer's Vs falls below `min_shear_velocity_ratio` of the one above it (0: any).
/// Under a layer much stiffer than the one below, the lowest root of the dispersion equation,
/// which the forward model takes for the fundamental mode, is a wave trapped in the soft layer: it
/// matches slow picks while the surface records the stiff layer's, and such models draw the chains
/// away.
pub fn allowed(shear_velocities: &[f64], min_shear_velocity_ratio: f64) -> bool {
    min_shear_velocity_ratio <= 0.0
        || shear_velocities
            .windows(2)
            .all(|pair| pair[1] >= min_shear_velocity_ratio * pair[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stiff_layer_over_a_soft_one_is_refused_beyond_the_drop_allowed() {
        assert!(allowed(&[300.0, 250.0, 400.0], 0.8));
        assert!(!allowed(&[700.0, 200.0, 400.0], 0.8));
        assert!(allowed(&[700.0, 200.0], 0.0));
    }
}
