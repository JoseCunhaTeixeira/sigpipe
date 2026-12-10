"""The steps of sigpipe.algorithms.inversion: each place's curves inverted, at the middle of
their acquisition."""

from pathlib import Path
from typing import Literal, override

from pydantic import Field

from sigpipe.algorithms.inversion.dispersion.seismic.mcmc import inversion_mcmc
from sigpipe.objects.dispersion.dispersion import DispersionCurves, known_position
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.inversion.inversion import (
    MODEL_DEPTH_STEP_M,
    AnyPrior,
    FreeLayers,
    InversionResult,
    Sampling,
)
from sigpipe.objects.model import Positive
from sigpipe.pipelines.step import EachStep


class InversionMCMC(EachStep[DispersionCurves, InversionResult]):
    """Each place's curves inverted together for layered shear velocities, sampled by Markov
    chains (inversion_mcmc)."""

    step: Literal["InversionMCMC"] = "InversionMCMC"
    prior: AnyPrior = FreeLayers()
    sampling: Sampling = Sampling()
    depth_step_m: Positive = Field(default=MODEL_DEPTH_STEP_M, description="m")
    chain_jobs: int = Field(default=1, ge=1, description="processes")
    seed: int | None = None

    @override
    def __call__(self, item: DispersionCurves) -> InversionResult:
        return inversion_mcmc(
            item.curves,
            known_position(item.curves[0]),
            prior=self.prior,
            sampling=self.sampling,
            depth_step_m=self.depth_step_m,
            chain_jobs=self.chain_jobs,
            seed=self.seed,
        )


class InversionSilex(EachStep[DispersionCurves, PetroModel]):
    """Each place's soil column, predicted from its rayleigh_0 curve by the Silex model in
    `model_folder` (inversion_silex; keras, which it runs on, imported when it runs)."""

    step: Literal["InversionSilex"] = "InversionSilex"
    model_folder: Path = Field(description="the Silex model's folder")

    @override
    def __call__(self, item: DispersionCurves) -> PetroModel:
        from sigpipe.algorithms.inversion.dispersion.petro.silex import inversion_silex

        return inversion_silex(
            item.curves, known_position(item.curves[0]), model_folder=self.model_folder
        )
