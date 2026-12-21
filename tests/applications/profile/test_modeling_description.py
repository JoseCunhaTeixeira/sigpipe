"""A profile's description (applications.profile.modeling): its sections, the checks that refuse
what makes no profile, and reading it from YAML, its errors explained."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from described_profiles import BASE, FAULT, changed, pulse_rows
from layered_grounds import layered
from pydantic import ValidationError
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.modeling import (
    ChangingGround,
    ColumnGround,
    ProfileDescription,
    ProfileNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    described_ground,
    located_in,
    placed_as,
    read_description,
    receiver_depths_m,
    receiver_positions_m,
    receiver_spacing_m,
    shot_count,
    shot_depths_m,
    shot_positions_m,
    unplaced,
)
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import (
    BandWavelet,
    FileWavelet,
    Klauder,
    Ormsby,
    Ricker,
    Sinusoid,
)
from sigpipe.objects.grounds.drawing import Circle, Drawing, DrawingFile, DrawnGround, Layer
from sigpipe.objects.grounds.ground import GridFile, SectionFile
from sigpipe.objects.grounds.velocity_model import Elastic, VelocitySection
from sigpipe.objects.model import save_yaml

SOIL = layered((3.0, 10.0), (200.0, 500.0), (500.0, 1_200.0), (1_800.0, 2_000.0))
GRID = BASE.replace(ground=GridFile(path=Path("grid.hdf5")))  # hashable, which a column is not


def written(tmp_path: Path, values: dict[str, Any]) -> Path:
    """`values` written as a profile description: BASE's, with `values` over its sections."""
    base = yaml.safe_load(BASE.model_dump_json())
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(base | values), encoding="utf-8")
    return path


def test_every_section_is_required_but_the_noise_and_the_seed() -> None:
    sections = {name: getattr(BASE, name) for name in ProfileDescription.model_fields}
    for name in sections.keys() - {"noise", "seed"}:
        left = {key: value for key, value in sections.items() if key != name}
        with pytest.raises(ValidationError, match=name):
            ProfileDescription(**left)
    left = {key: value for key, value in sections.items() if key not in ("noise", "seed")}
    quiet = ProfileDescription(**left)
    assert quiet.noise == ProfileNoise() and not quiet.noise.clean and quiet.seed == 0


def test_a_description_reads_from_yaml_with_its_defaults(tmp_path: Path) -> None:
    path = written(
        tmp_path,
        {
            "receivers": {"count": 12, "spacing_m": 2.0},
            "noise": {
                "snr_db": 15.0,
                "bad_traces": [["dead", 3]],
                "min_frequency_hz": 5.0,
                "max_frequency_hz": 40.0,
            },
        },
    )

    description = read_description(path)

    assert description.receivers == Receivers(count=12, spacing_m=2.0)
    assert description.noise.bad_traces == (("dead", 3),)
    assert (description.noise.min_frequency_hz, description.noise.max_frequency_hz) == (5.0, 40.0)
    assert description.noise.snr_db == 15.0 and description.noise.burst_count == 0
    # Without a signal-to-noise ratio a profile has no white noise.
    assert read_description(written(tmp_path, {"noise": {"burst_count": 2}})).noise.snr_db is None
    assert ProfileNoise().snr_db is None


def test_an_unknown_key_is_refused_and_explained(tmp_path: Path) -> None:
    path = written(tmp_path, {"receivers": {"count": 12, "spacing": 1}})

    with pytest.raises(ValueError) as refused:
        read_description(path)

    said = str(refused.value)
    assert str(path) in said
    assert "receivers.spacing: unknown parameter" in said and "Did you mean spacing_m?" in said


def test_an_old_noise_key_is_refused_by_name(tmp_path: Path) -> None:
    # The band written before its two edges were named in full.
    path = written(tmp_path, {"noise": {"band_hz": [5.0, 40.0]}})

    with pytest.raises(ValueError) as refused:
        read_description(path)

    said = str(refused.value)
    assert "noise.band_hz: unknown parameter" in said
    assert "min_frequency_hz, max_frequency_hz" in said


def test_a_value_that_makes_no_profile_is_explained_where_it_is(tmp_path: Path) -> None:
    path = written(tmp_path, {"ground": {"kind": "rock"}, "seed": -1})

    with pytest.raises(ValueError) as refused:
        read_description(path)

    lines = str(refused.value).splitlines()
    assert any(line.startswith("- ground.kind:") for line in lines), lines
    assert any(line.startswith("- seed:") for line in lines), lines


def test_a_file_that_is_not_yaml_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "profile.yaml"
    path.write_text("ground: [unclosed", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML"):
        read_description(path)


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"receivers__count": 1}, "count", id="one receiver"),
        pytest.param({"receivers__spacing_m": 0.0}, "spacing_m", id="no spacing"),
        pytest.param({"receivers__spacing_m": math.nan}, "spacing_m", id="NaN spacing"),
        pytest.param({"record__sampling_frequency_hz": 0.0}, "sampling_frequency_hz", id="no rate"),
        pytest.param({"record__duration_s": 0.0}, "duration_s", id="no duration"),
        pytest.param({"record__duration_s": 1e-4}, "sample", id="not a sample long"),
        pytest.param({"shots__every": 0}, "every", id="shots every 0"),
        pytest.param({"shots__positions_m": (5.0, 1.0)}, "order", id="shots out of order"),
        pytest.param({"shots__positions_m": (1.0,), "shots__every": 2}, "every", id="both"),
        pytest.param({"shots__times_s": (0.0,)}, "times_s", id="a time for two shots"),
        pytest.param({"shots__times_s": (0.0, 2.0)}, "times_s", id="a time past the record"),
        pytest.param({"noise__snr_db": math.inf}, "snr_db", id="infinite SNR"),
        pytest.param({"noise__snr_db": math.nan}, "snr_db", id="NaN SNR"),
        pytest.param(
            {
                "noise__snr_db": None,
                "noise__min_frequency_hz": 10.0,
                "noise__max_frequency_hz": 40.0,
            },
            "A noise band needs snr_db",
            id="a band without a signal-to-noise ratio",
        ),
        pytest.param(
            {"noise__min_frequency_hz": math.nan, "noise__max_frequency_hz": 40.0},
            "min_frequency_hz",
            id="a NaN band edge",
        ),
        pytest.param(
            {"noise__min_frequency_hz": 10.0, "noise__max_frequency_hz": math.inf},
            "max_frequency_hz",
            id="an infinite edge",
        ),
        pytest.param(
            {"noise__min_frequency_hz": 0.0, "noise__max_frequency_hz": 40.0},
            "min_frequency_hz",
            id="a band from 0 Hz",
        ),
        pytest.param(
            {"noise__min_frequency_hz": -5.0, "noise__max_frequency_hz": 40.0},
            "min_frequency_hz",
            id="a negative edge",
        ),
        pytest.param(
            {"noise__min_frequency_hz": 40.0, "noise__max_frequency_hz": 10.0},
            "needs min_frequency_hz below max_frequency_hz",
            id="a reversed band",
        ),
        pytest.param(
            {"noise__min_frequency_hz": 10.0, "noise__max_frequency_hz": 10.0},
            "needs min_frequency_hz below max_frequency_hz",
            id="an empty band",
        ),
        pytest.param(
            {"noise__min_frequency_hz": 10.0},
            "both min_frequency_hz and max_frequency_hz",
            id="a band's low edge alone",
        ),
        pytest.param(
            {"noise__max_frequency_hz": 40.0},
            "both min_frequency_hz and max_frequency_hz",
            id="a band's high edge alone",
        ),
        pytest.param(
            {"noise__min_frequency_hz": 10.0, "noise__max_frequency_hz": 250.0},
            "max_frequency_hz must be below the Nyquist",
            id="up to the Nyquist",
        ),
        pytest.param(
            {"noise__min_frequency_hz": 10.0, "noise__max_frequency_hz": 300.0},
            "max_frequency_hz must be below the Nyquist",
            id="over the Nyquist",
        ),
        pytest.param({"noise__burst_count": -1}, "burst_count", id="negative bursts"),
        pytest.param({"noise__spike_count": -1}, "spike_count", id="negative spikes"),
        pytest.param({"noise__bad_traces": (("burnt", 3),)}, "bad_traces", id="an unknown kind"),
        pytest.param({"noise__bad_traces": (("dead", 12),)}, "receiver", id="past the last"),
        pytest.param({"noise__bad_traces": (("dead", -1),)}, "receiver", id="a negative receiver"),
        pytest.param(
            {"noise__min_trigger_error_s": 0.02, "noise__max_trigger_error_s": 0.01},
            "min_trigger_error_s must be at most max_trigger_error_s",
            id="a reversed range",
        ),
        pytest.param(
            {"noise__min_trigger_error_s": -0.01, "noise__max_trigger_error_s": 0.01},
            "min_trigger_error_s",
            id="a negative error",
        ),
        pytest.param(
            {"noise__max_trigger_error_s": 2.0},
            "max_trigger_error_s must be less than the record length",
            id="past the record",
        ),
        pytest.param({"noise__draw": -1}, "draw", id="a negative draw"),
        pytest.param({"seed": -1}, "seed", id="a negative seed"),
        pytest.param(
            {"specfem2d__geometry": "plane"}, "geometry", id="a geometry that does not exist"
        ),
        pytest.param({"specfem2d__points_per_wavelength": 0.0}, "points", id="no points"),
        pytest.param({"specfem2d__time_step_s": -1e-4}, "time_step_s", id="a negative step"),
        pytest.param(
            {"specfem2d__pml_element_count": 0}, "pml_element_count", id="no absorbing layer"
        ),
        pytest.param(
            {"specfem2d__par_file_entries": (("AXISYM", True),)},
            "par_file_entries: AXISYM is set from how each shot is meshed. Remove it.",
            id="one the runs write",
        ),
        pytest.param(
            {"specfem2d__par_file_entries": (("GPU_MODE", True),)},
            "par_file_entries: GPU_MODE is set from the SPECFEM2D build found. Remove it.",
            id="the GPU, which the runs choose",
        ),
        pytest.param(
            {"specfem2d__par_file_entries": (("NOT_AN_ENTRY", 1),)},
            "par_file_entries: NOT_AN_ENTRY is not an entry of SPECFEM2D's Par_file",
            id="one SPECFEM2D lacks",
        ),
        pytest.param(
            {
                "specfem2d__par_file_entries": (
                    ("time_stepping_scheme", 1),
                    ("time_stepping_scheme", 2),
                )
            },
            "par_file_entries: time_stepping_scheme is given twice",
            id="twice",
        ),
        pytest.param({"record__quantity": "speed"}, "quantity", id="a quantity not recorded"),
        pytest.param(
            {"specfem2d__absorbing_boundary": "sponge"},
            "absorbing_boundary",
            id="an unknown absorber",
        ),
        pytest.param(
            {"specfem2d__standard_linear_solid_count": 6},
            "standard_linear_solid_count",
            id="six linear solids",
        ),
        pytest.param(
            {"specfem2d__bulk_quality_factor": 0.0}, "bulk_quality_factor", id="no bulk Q"
        ),
        pytest.param({"specfem2d__source_type": "dipole"}, "source_type", id="an unknown source"),
        pytest.param(
            {"specfem2d__geometry": "axisymmetric", "specfem2d__source_type": "horizontal"},
            "horizontal",
            id="a horizontal force on the axis",
        ),
        pytest.param(
            {"specfem2d__geometry": "axisymmetric", "specfem2d__source_type": "explosion"},
            "explosion",
            id="an explosion on the axis",
        ),
        pytest.param(
            {"specfem2d__geometry": "axisymmetric", "specfem2d__absorbing_boundary": "stacey"},
            "Stacey",
            id="Stacey on the axis",
        ),
        pytest.param(
            {"quality_factor": None, "specfem2d__bulk_quality_factor": 50.0},
            "takes no bulk_quality_factor",
            id="a bulk Q on an elastic profile",
        ),
        pytest.param({"quality_factor": 0.0}, "quality_factor", id="no quality factor"),
        pytest.param({"quality_factor": -30.0}, "quality_factor", id="a negative quality factor"),
        pytest.param({"quality_factor": math.nan}, "quality_factor", id="a NaN quality factor"),
    ],
)
def test_a_description_refuses_what_makes_no_profile(changes: dict[str, Any], said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        changed(BASE, **changes)


PLACED = (0.0, 1.5, 4.0, 7.0, 12.0)


def test_receivers_placed_one_by_one() -> None:
    placed = Receivers(positions_m=PLACED)
    assert receiver_positions_m(placed) == PLACED
    assert placed.count is None and receiver_spacing_m(placed) == 2.75  # the gaps' median
    assert receiver_spacing_m(Receivers(positions_m=PLACED, spacing_m=1.0)) == 1.0  # given
    regular = Receivers(count=4, spacing_m=5.0)
    assert receiver_positions_m(regular) == (0.0, 5.0, 10.0, 15.0) and regular.positions_m is None


def test_placed_receivers_read_back_as_written(tmp_path: Path) -> None:
    description = GRID.replace(
        ground=GridFile(path=tmp_path / "grid.hdf5"), receivers=Receivers(positions_m=PLACED)
    )
    save_yaml(description, tmp_path / "profile.yaml")
    assert read_description(tmp_path / "profile.yaml") == description


@pytest.mark.parametrize(
    ("given", "said"),
    [
        pytest.param({"positions_m": (0.0,)}, "two", id="one receiver placed"),
        pytest.param({"positions_m": (0.0, 12.0, 6.0)}, "must increase", id="out of order"),
        pytest.param(
            {"positions_m": (0.0, 6.0, 6.0, 12.0)}, "must increase", id="two at one place"
        ),
        pytest.param({"positions_m": (0.0, math.nan, 12.0)}, "positions_m", id="a NaN position"),
        pytest.param({"positions_m": (0.0, 6.0, 12.0), "count": 4}, "count", id="not their count"),
        pytest.param({}, "positions_m, or count and spacing_m", id="no place at all"),
        pytest.param({"count": 4}, "count and spacing_m", id="a count without a spacing"),
    ],
)
def test_placed_receivers_refuse_what_places_none(given: dict[str, Any], said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        Receivers(**given)


def test_receivers_and_shots_stand_at_their_depths(tmp_path: Path) -> None:
    # Each at its depth below the surface where it stands; none given, each on the surface.
    depths_m = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5)
    buried = changed(
        BASE,
        receivers__depths_m=depths_m,
        shots__positions_m=(-2.0, 13.0),
        shots__depths_m=(1.0, 0.0),
    )
    assert receiver_depths_m(buried.receivers) == depths_m
    assert shot_depths_m(buried) == (1.0, 0.0)
    assert receiver_depths_m(BASE.receivers) == (0.0,) * 12 and shot_depths_m(BASE) == (0.0, 0.0)
    save_yaml(buried, tmp_path / "profile.yaml")
    written_yaml = yaml.safe_load((tmp_path / "profile.yaml").read_text())
    assert written_yaml["shots"]["depths_m"] == [1.0, 0.0]
    assert written_yaml["receivers"]["depths_m"][:3] == [0.0, 0.5, 1.0]
    assert read_description(tmp_path / "profile.yaml") == buried


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param(
            {"receivers__depths_m": (1.0,) * 11},
            "depths_m must give each of the 12 receivers its depth, got 11",
            id="a depth short",
        ),
        pytest.param(
            {"receivers__depths_m": (-1.0,) + (0.0,) * 11}, "depths_m", id="above the surface"
        ),
        pytest.param({"receivers__depths_m": (math.nan,) * 12}, "depths_m", id="a NaN depth"),
        pytest.param(
            {"shots__depths_m": (1.0, 1.0)},
            "depths_m needs the shots' positions_m",
            id="the shots a rule draws",
        ),
        pytest.param(
            {"shots__positions_m": (-2.0, 13.0), "shots__depths_m": (1.0,)},
            "depths_m must give each of the 2 shots its depth, got 1",
            id="a shot's depth short",
        ),
    ],
)
def test_depths_refuse_what_places_no_receiver_or_shot(changes: dict[str, Any], said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        changed(BASE, **changes)


def test_a_profile_waits_for_its_receivers_and_shots() -> None:
    # A new profile has neither; what it lacks first is said, the receivers before a shot.
    bare = changed(BASE, receivers=None, shots=Shots(positions_m=()))
    assert unplaced(bare) == "Place the receivers first"
    assert receiver_positions_m(None) == () and shot_count(bare) == 0
    assert unplaced(changed(BASE, receivers=None)) == "Place the receivers first"
    assert shot_positions_m(changed(BASE, receivers=None)) == ()  # the rule places none
    assert unplaced(changed(BASE, shots=Shots(positions_m=()))) == "Place a shot first"
    assert unplaced(BASE) is None


def test_shots_by_hand_may_be_none(tmp_path: Path) -> None:
    none = changed(BASE, shots=Shots(positions_m=()))
    assert shot_positions_m(none) == () and shot_count(none) == 0
    save_yaml(none, tmp_path / "profile.yaml")
    assert read_description(tmp_path / "profile.yaml") == none


def test_end_shots_stand_next_to_the_profile() -> None:
    # BASE's 12 receivers 1 m apart, shots between them: the end shots half a spacing out.
    near = changed(BASE, shots=Shots(between=True, end_spacing_count=1))
    assert shot_positions_m(near) == (-0.5, 11.5)
    with pytest.raises(ValidationError, match="end_spacing_count"):
        Shots(end_spacing_count=0)
    with pytest.raises(ValidationError, match="end_spacing_count"):
        Shots(positions_m=(0.0,), end_spacing_count=1)


def test_given_shots_take_their_times_one_each() -> None:
    given = changed(BASE, shots__positions_m=(-4.0, 10.0, 50.0), shots__times_s=(0.0, 0.01, 0.0))
    assert given.shots.positions_m == (-4.0, 10.0, 50.0) and given.shots.times_s == (0.0, 0.01, 0.0)
    # Drawn shots: two ends and the shots every 4 receivers inside, a time each.
    every = changed(BASE, shots__every=4, shots__times_s=(0.0,) * 4)
    assert every.shots.times_s == (0.0,) * 4 and shot_count(every) == 4


def test_a_description_is_a_hashable_value() -> None:
    passed = changed(
        GRID, specfem2d__par_file_entries=(("time_stepping_scheme", 2),), noise__draw=2
    )
    assert hash(passed) == hash(passed.replace())
    twin = GRID.replace()
    assert twin == GRID and hash(twin) == hash(GRID)
    assert len({GRID, twin, changed(GRID, seed=2)}) == 2  # pyright: ignore[reportUnhashable]  # frozen, its values hashable
    with pytest.raises(ValidationError, match="frozen"):
        GRID.seed = 3  # pyright: ignore[reportAttributeAccessIssue]


def test_the_grounds_files_are_read_beside_the_description(tmp_path: Path) -> None:
    layers = layered((3.0, 10.0), (200.0, 500.0), (500.0, 1_200.0), (1_800.0, 2_000.0))
    ground_grid(layers, np.array([0.0, 10.0]), 0.5, 20.0).save(tmp_path / "ground.hdf5")
    models = tuple(
        layered((3.0, 10.0), (200.0 + x, 500.0), (500.0, 1_200.0), (1_800.0, 2_000.0), x)
        for x in (0.0, 10.0)
    )
    VelocitySection(models=models).save(tmp_path / "section.json")

    grid = read_description(written(tmp_path, {"ground": {"kind": "grid", "path": "ground.hdf5"}}))
    section = read_description(
        written(tmp_path, {"ground": {"kind": "section", "path": "section.json"}})
    )
    column = read_description(
        written(tmp_path, {"ground": {"kind": "column", "column": layers.model_dump(mode="json")}})
    )

    assert grid.ground == GridFile(path=tmp_path / "ground.hdf5")
    assert section.ground == SectionFile(path=tmp_path / "section.json")
    assert isinstance(column.ground, ColumnGround)
    assert column.ground.column.model_dump_json() == layers.model_dump_json()
    assert described_ground(grid) == described_ground(grid.replace()) and (
        described_ground(section).positions_m.tolist() == [0.0, 10.0]  # pyright: ignore[reportAttributeAccessIssue]
    )
    assert described_ground(column.replace(ground=ColumnGround(column=layers))) == layers


def test_a_drawing_is_read_beside_the_description_and_painted(tmp_path: Path) -> None:
    rock = Elastic(
        shear_velocity_m_per_s=400.0,
        compressional_velocity_m_per_s=900.0,
        density_kg_per_m3=2_000.0,
    )
    drawing = Drawing(
        span_m=(-5.0, 25.0),
        depth_m=8.0,
        cell_m=(0.5, 0.25),
        layers=(Layer(name="rock", material=rock),),
        shapes=(Circle(name="lens", center_m=(10.0, 3.0), radius_m=1.0, material=rock),),
    )
    drawing.save(tmp_path / "drawing.json")

    description = read_description(
        written(tmp_path, {"ground": {"kind": "drawing", "path": "drawing.json"}})
    )
    ground = described_ground(description)

    assert description.ground == DrawingFile(path=tmp_path / "drawing.json")
    assert isinstance(ground, DrawnGround) and ground.drawing == drawing
    assert ground.span_m == (-5.0, 25.0)
    with pytest.raises(ValueError, match=r"ground\.path"):  # a drawing without a file
        read_description(written(tmp_path, {"ground": {"kind": "drawing"}}))


def test_a_ground_that_changes_along_the_profile_is_a_ground_of_its_own() -> None:
    assert FAULT.kind == "changing" and isinstance(FAULT, ChangingGround)
    assert described_ground(BASE.replace(ground=FAULT)) == FAULT.ground


@pytest.mark.parametrize(
    "wavelet",
    [
        {"kind": "band", "min_frequency_hz": 5.0, "max_frequency_hz": 60.0},
        {"kind": "ricker", "peak_frequency_hz": 25.0},
        {
            "kind": "ormsby",
            "rise_start_frequency_hz": 3.0,
            "rise_end_frequency_hz": 6.0,
            "fall_start_frequency_hz": 50.0,
            "fall_end_frequency_hz": 70.0,
            "pulse_duration_s": 0.3,
        },
        {
            "kind": "klauder",
            "start_frequency_hz": 5.0,
            "end_frequency_hz": 70.0,
            "sweep_duration_s": 6.0,
        },
        {"kind": "sinusoid", "frequency_hz": 25.0, "cycle_count": 4.0},
    ],
    ids=["band", "ricker", "ormsby", "klauder", "sinusoid"],
)
def test_a_description_reads_each_kind_of_wavelet(tmp_path: Path, wavelet: dict[str, Any]) -> None:
    path = written(tmp_path, {"source": {"wavelet": wavelet}})
    kind = {
        "band": BandWavelet,
        "ricker": Ricker,
        "ormsby": Ormsby,
        "klauder": Klauder,
        "sinusoid": Sinusoid,
    }
    assert read_description(path).source.wavelet == kind[wavelet["kind"]].model_validate(wavelet)


def test_a_wavelets_file_is_read_beside_the_description(tmp_path: Path) -> None:
    here = tmp_path / "here"
    here.mkdir()
    (here / "pulse.txt").write_text(pulse_rows(), encoding="utf-8")

    description = read_description(
        written(here, {"source": {"wavelet": {"kind": "file", "path": "pulse.txt"}}})
    )

    wavelet = description.source.wavelet
    assert wavelet == FileWavelet(path=here / "pulse.txt")
    assert wavelet.lead_time_s == pytest.approx(0.05) and wavelet.min_frequency_hz > 0.0
    # An absolute path is kept; located_in reads a relative one beside any folder.
    absolute = {"kind": "file", "path": str(here / "pulse.txt")}
    kept = read_description(written(tmp_path, {"source": {"wavelet": absolute}}))
    assert kept.source.wavelet == wavelet
    named = changed(BASE, source__wavelet=FileWavelet(path=Path("pulse.txt")))
    assert located_in(named, here).source.wavelet == wavelet
    assert located_in(named.replace(ground=GridFile(path=Path("grid.hdf5"))), here).ground == (
        GridFile(path=here / "grid.hdf5")
    )
    # The file is read where it is used: a missing one is said then, in a sentence.
    missing = read_description(
        written(here, {"source": {"wavelet": {"kind": "file", "path": "gone.txt"}}})
    )
    with pytest.raises(ValueError, match=r"gone\.txt does not exist"):
        missing.source.wavelet.sampled()


def test_a_file_named_up_out_of_a_folder_not_made_yet_is_read_where_it_lies(
    tmp_path: Path,
) -> None:
    (tmp_path / "pulse.txt").write_text(pulse_rows(), encoding="utf-8")
    named = changed(BASE, source__wavelet=FileWavelet(path=Path("../../pulse.txt")))

    # A folder not made yet (a drawing's, before it is saved) names the file from where it will be.
    wavelet = located_in(named, tmp_path / "drawings" / "new").source.wavelet

    assert isinstance(wavelet, FileWavelet) and wavelet.path == (tmp_path / "pulse.txt").resolve()
    assert wavelet.lead_time_s == pytest.approx(0.05)


def test_a_wavelet_without_its_kind_is_refused() -> None:
    # The files written before the kinds took every wavelet for a band: they are made again.
    with pytest.raises(ValidationError, match="kind"):
        ShotSource.model_validate({"wavelet": {"min_frequency_hz": 5.0, "max_frequency_hz": 60.0}})


def test_an_unknown_kind_of_wavelet_is_refused() -> None:
    with pytest.raises(ValidationError, match="gabor"):
        ShotSource.model_validate({"wavelet": {"kind": "gabor", "peak_frequency_hz": 20.0}})


def test_a_source_names_its_wavelet() -> None:
    with pytest.raises(ValidationError, match="wavelet"):
        ShotSource.model_validate({})


def test_the_quality_factor_is_the_profiles_not_the_sources_nor_the_settings(
    tmp_path: Path,
) -> None:
    # The ground's, in every layer (a medium's property): its own key at the top of the
    # description, null for an elastic profile. The source's and the settings' older keys are
    # refused.
    source = yaml.safe_load(BASE.source.model_dump_json()) | {"quality_factor": 30.0}
    with pytest.raises(ValueError, match=r"source\.quality_factor: unknown parameter"):
        read_description(written(tmp_path, {"source": source}))
    specfem2d = yaml.safe_load(BASE.specfem2d.model_dump_json()) | {"attenuation": False}
    with pytest.raises(ValueError, match=r"specfem2d\.attenuation: unknown parameter"):
        read_description(written(tmp_path, {"specfem2d": specfem2d}))
    left_out = yaml.safe_load(BASE.model_dump_json())
    del left_out["quality_factor"]
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(left_out), encoding="utf-8")
    with pytest.raises(ValueError, match=r"- quality_factor: required"):  # null says elastic
        read_description(path)
    elastic = read_description(written(tmp_path, {"quality_factor": None}))
    assert elastic.quality_factor is None
    assert read_description(written(tmp_path, {})).quality_factor == BASE.quality_factor


def test_the_specfem2d_section_reads_from_yaml(tmp_path: Path) -> None:
    path = written(
        tmp_path,
        {
            "specfem2d": {
                "geometry": "plane_strain",
                "absorbing_boundary": "stacey",
                "bulk_quality_factor": 60.0,
                "standard_linear_solid_count": 5,
                "source_type": "explosion",
                "time_step_s": 1e-4,
                "par_file_entries": [["OUTPUT_ENERGY", False], ["time_stepping_scheme", 2]],
            },
        },
    )
    assert read_description(path).specfem2d == Specfem2D(
        geometry="plane_strain",
        absorbing_boundary="stacey",
        bulk_quality_factor=60.0,
        standard_linear_solid_count=5,
        source_type="explosion",
        time_step_s=1e-4,
        par_file_entries=(("OUTPUT_ENERGY", False), ("time_stepping_scheme", 2)),
    )
    path = written(tmp_path, {"specfem2d": {"geometry": "axisymmetric", "source_type": "vertical"}})
    assert read_description(path).specfem2d == AXISYMMETRIC  # every other setting its default


@pytest.mark.parametrize("key", ["geometry", "source_type"])
def test_the_geometry_and_the_source_are_said_in_the_description(tmp_path: Path, key: str) -> None:
    # What the data are, never a default.
    values = {"geometry": "plane_strain", "source_type": "vertical"}
    del values[key]
    with pytest.raises(ValueError, match=rf"- specfem2d\.{key}: required"):
        read_description(written(tmp_path, {"specfem2d": values}))


def test_a_par_file_entry_the_runs_write_is_refused_where_the_file_is_read(tmp_path: Path) -> None:
    values = PLANE_STRAIN.model_dump(mode="json") | {"par_file_entries": [["DT", 1]]}
    path = written(tmp_path, {"specfem2d": values})

    with pytest.raises(ValueError) as refused:
        read_description(path)

    said = str(refused.value)
    assert "- specfem2d: par_file_entries: DT is set from the time step" in said


@pytest.mark.parametrize(
    ("old", "now"),
    [
        pytest.param("mode", "geometry", id="the geometry"),
        pytest.param("absorbing", "absorbing_boundary", id="the absorbing boundary"),
        pytest.param("q_kappa", "bulk_quality_factor", id="the bulk quality factor"),
        pytest.param("n_sls", "standard_linear_solid_count", id="the solids"),
        pytest.param("source", "source_type", id="the source"),
        pytest.param("time_step", "time_step_s", id="the time step"),
        pytest.param("pml_elements", "pml_element_count", id="the layers' elements"),
        pytest.param("k_max_pml", "max_pml_stretching", id="the stretching"),
        pytest.param("par_file", "par_file_entries", id="the Par_file's entries"),
    ],
)
def test_an_old_specfem2d_key_is_refused_by_name(tmp_path: Path, old: str, now: str) -> None:
    # The settings written before SPECFEM2D's moved to sigpipe, and named in full with their units.
    path = written(tmp_path, {"specfem2d": {old: None}})

    with pytest.raises(ValueError) as refused:
        read_description(path)

    allowed = ", ".join(Specfem2D.model_fields)
    assert now in Specfem2D.model_fields
    assert f"specfem2d.{old}: unknown parameter. Allowed: {allowed}" in str(refused.value)


def test_a_column_ground_names_its_layers_in_full(tmp_path: Path) -> None:
    column = {
        "thicknesses_m": [2.0, 4.0],
        "shear_velocities_m_per_s": [150.0, 300.0],
        "compressional_velocities_m_per_s": [350.0, 700.0],
        "densities_kg_per_m3": [1_700.0, 1_900.0],
        "position": {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0},
    }
    ground = {"kind": "column", "column": column}

    description = read_description(written(tmp_path, {"ground": ground}))

    assert isinstance(description.ground, ColumnGround)
    assert description.ground.column.column(0.0).shear_velocities_m_per_s.tolist() == [150.0, 300.0]
    old = {key: value for key, value in column.items() if key != "shear_velocities_m_per_s"}
    old["vs"] = column["shear_velocities_m_per_s"]
    with pytest.raises(ValueError) as refused:
        read_description(written(tmp_path, {"ground": {"kind": "column", "column": old}}))
    assert "vs: unknown parameter" in str(refused.value)
    layers = {"kind": "layers", "thicknesses_m": column["thicknesses_m"]}
    with pytest.raises(ValueError, match="layers"):  # the ground's kind before sigpipe's column
        read_description(written(tmp_path, {"ground": layers}))


def test_a_profile_description_has_no_mode_no_field_no_generator_and_no_drawn_ground(
    tmp_path: Path,
) -> None:
    # A synthetic profile is an active profile modeled by SPECFEM2D: what modeled the others is
    # gone.
    for key in ("mode", "field", "generator"):
        with pytest.raises(ValueError, match=f"{key}: unknown parameter"):
            read_description(written(tmp_path, {key: "active"}))
    with pytest.raises(ValueError, match="traffic_strength: unknown parameter"):
        read_description(written(tmp_path, {"noise": {"traffic_strength": 1.0}}))
    with pytest.raises(ValueError, match=r"ground\.kind"):
        read_description(written(tmp_path, {"ground": {"kind": "drawn", "family": "steps"}}))
    assert set(ProfileDescription.model_fields) == {
        "ground",
        "quality_factor",
        "receivers",
        "shots",
        "record",
        "source",
        "noise",
        "specfem2d",
        "seed",
    }
    assert {"traffic_strength", "min_trigger_error"} & set(ProfileNoise.model_fields) == set()
    assert (
        BASE.record
        == Recording(duration_s=0.5, sampling_frequency_hz=500.0, quantity="displacement")
        and BASE.shots == Shots()
    )


def _profile(
    kind: ProfileKind, sources_m: tuple[float | None, ...], durations_s: tuple[float, ...]
) -> Profile:
    """Three receivers at 0, 1 and 2 m; a record per source (None: passive), sampled at 1 000 Hz."""
    return Profile(
        name="p",
        kind=kind,
        records=tuple(
            Record(
                name=f"{i}.sg2",
                trace_count=3,
                sampling_frequency_hz=1_000.0,
                duration_s=duration_s,
                source=None if x_m is None else Coordinate(x_m=x_m, y_m=0.0, z_m=0.0),
                trigger_time_s=None,
            )
            for i, (x_m, duration_s) in enumerate(zip(sources_m, durations_s, strict=True))
        ),
        receivers=tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(3)),
        trace_indices=(0, 1, 2),
    )


def test_a_description_placed_as_an_active_profile_takes_its_receivers_shots_and_record() -> None:
    # Two hits at 13 m (the second a hair off): one shot; the longest record's length.
    profile = _profile(ProfileKind.ACTIVE, (13.0, -2.0, 13.0 + 1e-9), (1.0, 1.5, 1.0))
    placed = placed_as(BASE, profile)
    assert placed.receivers is not None
    assert placed.receivers.positions_m == (0.0, 1.0, 2.0)
    assert placed.shots.positions_m == (-2.0, 13.0)
    assert placed.record.duration_s == 1.5
    assert placed.record.sampling_frequency_hz == 1_000.0
    assert placed.record.quantity == BASE.record.quantity
    assert (placed.source, placed.ground, placed.specfem2d) == (
        BASE.source,
        BASE.ground,
        BASE.specfem2d,
    )


def test_receivers_at_one_place_are_one_receiver() -> None:
    # A receiver twice at 1 m (the second a hair off), as a shot twice at one place: one there.
    profile = _profile(ProfileKind.ACTIVE, (-2.0,), (1.0,))
    twice = Coordinate(x_m=1.0 + 1e-9, y_m=0.0, z_m=0.0)
    profile = profile.replace(
        receivers=(*profile.receivers[:2], twice, profile.receivers[2]),
        trace_indices=(0, 1, 2, 3),
    )
    placed = placed_as(BASE, profile)
    assert placed.receivers is not None
    assert placed.receivers.positions_m == pytest.approx((0.0, 1.0, 2.0), abs=POSITION_MARGIN_M)


def test_a_description_placed_as_a_passive_profile_takes_its_receivers_alone() -> None:
    placed = placed_as(BASE, _profile(ProfileKind.PASSIVE, (None, None), (1_800.0, 1_800.0)))
    assert placed.receivers is not None
    assert placed.receivers.positions_m == (0.0, 1.0, 2.0)
    assert placed.shots.positions_m == ()
    assert placed.record == BASE.record
