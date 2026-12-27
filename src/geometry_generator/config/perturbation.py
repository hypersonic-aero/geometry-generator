"""[geometry.perturbation] table: a Fourier wall perturbation, on any geometry type.

    [geometry.perturbation]
    x_start = 0.1             # onset ramp begins, axial [m]
    x_end = 0.2               # offset ramp ends, axial [m]
    ramp_length = 0.01        # onset and offset, along the wall [m]

    [[geometry.perturbation.modes]]
    wavelength = 4.0e-3       # along the wall [m]
    amplitude = 50.0e-6       # along the wall normal [m]
    phase_deg = 0.0           # at the stagnation point [deg]

Positions are axial (x_start, x_end, measured from the stagnation point like the
body's length); lengths along the wall (wavelength, ramp_length) are arc lengths of
the smooth body. Axial positions because they are what a drawing or a measurement of
a model gives, and they stay put when the nose radius changes (an arc length from the
stagnation point would shift with the nose). The model itself works in arc length:
build() converts the two positions once, on the body.

The table sits inside [geometry], so it belongs to the body wherever the body is
read: a geometry file, or a [geometry] table written straight into a tool's config.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from geometry_generator.perturbation import FourierMode, PerturbedProfile, WallPerturbation
from geometry_generator.profile import BaseProfile2D, arc_length_at_x


# --------------------------------------------------
# [[geometry.perturbation.modes]]
# --------------------------------------------------
class ModeConfig(BaseModel):
    """One Fourier mode, amplitude cos(2 pi s / wavelength + phase)."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    wavelength: float = Field(gt=0.0, allow_inf_nan=False, description="Along the wall [m]")
    amplitude: float = Field(
        allow_inf_nan=False,
        description="Along the wall normal [m]; positive: into the flow at phase 0",
    )
    phase_deg: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description="Phase at the stagnation point (s = 0) [deg]",
    )
    azimuthal_order: int = Field(default=0, description="Azimuthal order m (0: axisymmetric)")

    @field_validator("azimuthal_order")
    @classmethod
    def _check_axisymmetric(cls, azimuthal_order: int) -> int:
        """Accept m = 0 only: every output here is a 2D wall (one meridian)."""

        # check
        if azimuthal_order != 0:
            raise ValueError(
                f"azimuthal_order = {azimuthal_order} makes a 3D wall; the perturbation model "
                "has azimuthal modes, but this geometry's outputs are 2D: use 0"
            )

        return azimuthal_order


# --------------------------------------------------
# [geometry.perturbation]
# --------------------------------------------------
class PerturbationConfig(BaseModel):
    """Fourier wall perturbation over an axial range, with smooth onset and offset."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    x_start: float = Field(
        ge=0.0,
        allow_inf_nan=False,
        description="Axial position where the onset ramp begins [m]",
    )
    x_end: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="Axial position where the offset ramp ends [m]",
    )
    ramp_length: float = Field(
        ge=0.0,
        allow_inf_nan=False,
        description="Length of the onset and of the offset, along the wall [m]",
    )
    modes: list[ModeConfig] = Field(min_length=1, description="Fourier modes")

    # model validator decorator: check that the axial range is valid
    @model_validator(mode="after")
    def _check_range(self) -> PerturbationConfig:
        """Check x_end lies past x_start."""

        # check that x_end is after x_start
        if self.x_end <= self.x_start:
            raise ValueError(
                f"[geometry.perturbation] x_end ({self.x_end}) must lie past x_start "
                f"({self.x_start})"
            )

        return self

    # build the perturbation on a given body
    def build(self, body: BaseProfile2D) -> PerturbedProfile:
        """generate the perturbation on a body: positions to arc length, phases to radians.

        Args:
            body: The smooth body.

        Returns:
            The wavy wall.

        Raises:
            ValueError: If the range lies off the body, its ramps don't fit, or it
                contains a body junction (messages start with [geometry.perturbation]).
        """

        try:
            # positions from x to the body's arc length
            s_start, s_end = arc_length_at_x(body, [self.x_start, self.x_end])

            # modes, phases in radians
            modes = []
            for mode in self.modes:
                fourier_mode = FourierMode(
                    amplitude=mode.amplitude,
                    wavelength=mode.wavelength,
                    phase=math.radians(mode.phase_deg),
                    azimuthal_order=mode.azimuthal_order,
                )
                modes.append(fourier_mode)

            # build
            perturbation = WallPerturbation(
                modes=tuple(modes),
                s_start=float(s_start),
                s_end=float(s_end),
                ramp_length=self.ramp_length,
            )
            wall = PerturbedProfile(base=body, perturbation=perturbation)
        except ValueError as error:
            raise ValueError(f"[geometry.perturbation] {error}") from None

        return wall
