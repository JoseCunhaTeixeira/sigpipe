"""The seismic inversion: layered Vs models sampled against picked dispersion curves.

- mcmc.py: the inversion (inversion_mcmc), its parts run and gathered into its result.
- transdimensional.py: the layers chosen by the data, reversible-jump chains with parallel
  tempering (run_chain).
- dream.py: the layers given, the chains run together, DREAM(ZS) (sample).
- chains.py: what the chains sampled, as the chains and marginals figures draw it
  (inversion_chains, marginals).
- curves.py: what both samplers share: the picked curves as they are predicted, and the
  likelihood's noise factor.
- posterior.py: the kept models summarised: what each sampled (sampled_values), the spreads of
  their shear velocities and curves (shear_velocity_spread, dispersion_spread), a model's curve
  for a picked one (predicted_curve).
"""
