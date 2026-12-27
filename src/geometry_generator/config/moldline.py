"""Moldline configuration file: parse and validate the TOML, build the profile.

The file holds a [geometry] table (the shared contract in config.geometry), the
[points] per profile piece, and the [output] file.

A wavy wall ([geometry.perturbation]) is sampled like any other profile, equally
spaced on each piece; [points] points_per_wavelength then sets the largest step the
waves allow, and the count of the piece the waves lie on is raised to give it. The
[points] counts are then minimums: a count that already resolves the waves is kept.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from geometry_generator.config.geometry import GeometryConfig
from geometry_generator.writers import WRITERS

# --------------------------------------------------
# constants
# --------------------------------------------------
# [points] keys of the profile pieces, in order along the profile
_COUNT_NAMES = ("n_nose", "n_body", "n_cylinder")


# --------------------------------------------------
# [points] and [output]
# --------------------------------------------------
class PointsConfig(BaseModel):
    """Points per profile piece, each count including both ends of its piece."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    n_nose: int = Field(default=91, ge=2, description="Points on the nose arc")
    n_body: int = Field(default=200, ge=2, description="Points on the body")
    n_cylinder: int | None = Field(
        default=None, ge=2, description="Points on the cylinder (geometries with a cylinder only)"
    )
    points_per_wavelength: int | None = Field(
        default=None,
        ge=4,
        description="Points per shortest wavelength of a wavy wall ([geometry.perturbation] only)",
    )


class OutputConfig(BaseModel):
    """Output file; a relative path is resolved against the config file's folder."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    file: Path = Field(
        default=Path("moldline.csv"),
        description="Moldline file; the extension picks the format (.csv, .dat)",
    )

    @field_validator("file")
    @classmethod
    def _check_extension(cls, file: Path) -> Path:
        """Reject extensions without a writer, so the error comes before any work."""

        # check against the writer registry
        extension = file.suffix.lower()
        if extension not in WRITERS:
            supported = ", ".join(WRITERS)
            raise ValueError(f"no moldline writer for '{file.suffix}'; supported: {supported}")

        return file


# --------------------------------------------------
# whole file
# --------------------------------------------------
class GeometryFileConfig(BaseModel):
    """Contents of a geometry TOML file."""

    # reject unknown sections
    model_config = ConfigDict(extra="forbid")

    geometry: GeometryConfig
    points: PointsConfig = Field(default_factory=PointsConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _check_points_match_the_pieces(self) -> GeometryFileConfig:
        """Check there is one point count per profile piece (n_cylinder only with a cylinder)."""

        # count the pieces (building the profile also runs its own checks)
        profile = self.geometry.build()
        n_pieces = len(profile.junctions) + 1
        has_cylinder = n_pieces == 3

        # check: n_cylinder exactly when there is a cylinder
        if has_cylinder and self.points.n_cylinder is None:
            raise ValueError("[points] n_cylinder is needed: the geometry has a cylinder")
        if not has_cylinder and self.points.n_cylinder is not None:
            raise ValueError("[points] n_cylinder is only for geometries with a cylinder")

        return self

    @model_validator(mode="after")
    def _check_points_per_wavelength_goes_with_the_waves(self) -> GeometryFileConfig:
        """Check points_per_wavelength is given exactly when the wall is wavy."""

        # check: points_per_wavelength exactly when the wall is perturbed
        points_per_wavelength = self.points.points_per_wavelength
        is_wavy = self.geometry.perturbation is not None
        if not is_wavy and points_per_wavelength is not None:
            raise ValueError(
                "[points] points_per_wavelength is only for a wavy wall ([geometry.perturbation])"
            )
        if is_wavy and points_per_wavelength is None:
            raise ValueError(
                "[points] points_per_wavelength is needed: the wall has a [geometry.perturbation]"
            )

        return self

    def _given_points_per_piece(self) -> list[int]:
        """Point counts as [points] gives them, in order: nose, body, then cylinder if any."""

        # build
        counts = [self.points.n_nose, self.points.n_body]
        if self.points.n_cylinder is not None:
            counts.append(self.points.n_cylinder)

        return counts

    def points_per_piece(self) -> list[int]:
        """Point counts to sample with, in order along the profile.

        The [points] counts, except on a wavy wall: there a piece the waves lie on gets
        at least the count that spaces its points at most shortest wavelength /
        points_per_wavelength apart. Each piece is sampled with equal steps, so that
        step holds along the whole piece; a larger one would alias the waves.

        Returns:
            One count per piece: nose, body, then cylinder if any.
        """

        # the counts as given; a smooth wall keeps them
        counts = self._given_points_per_piece()
        if self.geometry.perturbation is None:
            return counts

        # the waves' range and the largest step they allow
        wall = self.geometry.build()
        metadata = wall.metadata
        max_step = metadata.shortest_wavelength / self.points.points_per_wavelength

        # raise the count of every piece the waves lie on
        piece_bounds = [0.0, *wall.junctions.tolist(), wall.total_length]
        resolved_counts = []
        for index, n_points in enumerate(counts):
            piece_start = piece_bounds[index]
            piece_end = piece_bounds[index + 1]
            on_the_waves = piece_start < metadata.s_end and piece_end > metadata.s_start
            if on_the_waves:
                # steps needed, rounded up; the factor a hair below 1 keeps a piece of
                # exactly k steps (up to round-off) at k, not k + 1
                piece_length = piece_end - piece_start
                n_steps = math.ceil(piece_length / max_step * (1.0 - 1.0e-12))
                n_points = max(n_points, n_steps + 1)
            resolved_counts.append(n_points)

        return resolved_counts

    def raised_counts(self) -> dict[str, int]:
        """The [points] counts that points_per_piece() raised to resolve the waves.

        Returns:
            Each raised count's [points] key (e.g. "n_body") and the count sampled
            with; empty for a smooth wall, or when the given counts resolve the waves.
        """

        # the counts as given and as sampled, in order along the profile
        given_counts = self._given_points_per_piece()
        used_counts = self.points_per_piece()

        # collect the raised ones (zip stops at the last piece the profile has)
        raised = {}
        for count_name, given, used in zip(_COUNT_NAMES, given_counts, used_counts):
            if used > given:
                raised[count_name] = used

        return raised


# --------------------------------------------------
# public API
# --------------------------------------------------
def load_config(path: str | Path, expected_type: str | None = None) -> GeometryFileConfig:
    """Read and validate a geometry TOML file.

    A relative output path is resolved against the folder holding the config file.

    Args:
        path: Configuration file.
        expected_type: If given, the [geometry] type the file must describe
            (e.g. "cone" when called from `geometry cone run`).

    Returns:
        Validated configuration.

    Raises:
        OSError: If the file can't be read.
        tomllib.TOMLDecodeError: If the file isn't valid TOML.
        pydantic.ValidationError: If a value is missing, misspelled or out of range.
        ValueError: If the file describes a different geometry type than expected.
    """

    # convert to Path object
    path = Path(path)

    # read
    with path.open("rb") as stream:
        raw_dict = tomllib.load(stream)

    # validate
    config = GeometryFileConfig.model_validate(raw_dict)

    # check the file matches the command it was given to
    geometry_type = config.geometry.type
    if expected_type is not None and geometry_type != expected_type:
        raise ValueError(
            f"{path} describes a '{geometry_type}' geometry, not '{expected_type}'; "
            f"run it with: geometry {geometry_type} run -c {path}"
        )

    # resolve the output path relative to the config file
    output_file = path.parent / config.output.file
    resolved_output = OutputConfig(file=output_file)
    resolved_config = config.model_copy(update={"output": resolved_output})

    return resolved_config


def load_geometry(path: str | Path) -> GeometryConfig:
    """Read the body from a geometry TOML file, for tools that build on it.

    flow-theory and grid-generator point at the same geometry file (geometry.toml),
    so the body is defined once for a case. The whole file is validated, its [points]
    and [output] too, so a file that `geometry <type> run` would refuse is refused
    here as well.

    Args:
        path: Geometry file, e.g. geometry.toml.

    Returns:
        The validated [geometry] model (PlateConfig, WedgeConfig, ConeConfig,
        TangentOgiveConfig or VonKarmanConfig); its build() gives the wall (wavy with
        a [geometry.perturbation]), its build_body() the smooth body.

    Raises:
        OSError: If the file can't be read.
        tomllib.TOMLDecodeError: If the file isn't valid TOML.
        pydantic.ValidationError: If a value is missing, misspelled or out of range.
    """

    # read and validate the whole file
    geometry_file = load_config(path)

    # extract the body
    geometry = geometry_file.geometry

    return geometry
