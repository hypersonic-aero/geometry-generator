"""[geometry] table: one pydantic model per geometry type, each building its profile.

This is the shared geometry contract: the geometry CLI uses it, and so can other
tools that read the same [geometry] table (e.g. grid-generator).

Every type takes an optional [geometry.perturbation] table (config.perturbation).
build() gives the wall: the smooth body (build_body()), or the wavy wall laid on it
when the table is there.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from geometry_generator.blunted_tangent_ogive import BluntedTangentOgive
from geometry_generator.blunted_von_karman import BluntedVonKarman
from geometry_generator.blunted_wedge import BluntedWedge
from geometry_generator.config.perturbation import PerturbationConfig
from geometry_generator.profile import BaseProfile2D, Profile2D


# --------------------------------------------------
# keys and build() shared by every geometry type
# --------------------------------------------------
class _BodyConfig(BaseModel):
    """What every geometry type shares: the optional wall perturbation, and build()."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    perturbation: PerturbationConfig | None = Field(
        default=None,
        description="Fourier wall perturbation ([geometry.perturbation]); none: smooth wall",
    )

    def build_body(self) -> BaseProfile2D:
        """Build the smooth body; every geometry type implements this."""
        raise NotImplementedError

    def build(self) -> Profile2D:
        """Build the wall: the smooth body, or the wavy wall when there is a perturbation.

        Returns:
            The body (a BaseProfile2D), or a PerturbedProfile on it.

        Raises:
            ValueError: If the body's values don't fit together, or the perturbation
                doesn't fit on the body.
        """

        # smooth body
        body = self.build_body()

        # no perturbation: the body is the wall
        if self.perturbation is None:
            return body

        # the perturbation laid on the body
        wall = self.perturbation.build(body)

        return wall


# --------------------------------------------------
# [geometry]: one model per geometry type
# --------------------------------------------------
class PlateConfig(_BodyConfig):
    """Flat plate with a circular leading edge (upper half)."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    type: Literal["plate"]
    nose_radius: float = Field(gt=0.0, description="Nose radius r_n [m]")
    length: float = Field(gt=0.0, description="Axial length from the nose tip [m]")

    def build_body(self) -> BluntedWedge:
        """Build the smooth body (circular nose plus a body at zero half-angle)."""
        profile = BluntedWedge(nose_radius=self.nose_radius, length=self.length)
        return profile


class WedgeConfig(_BodyConfig):
    """Planar blunted wedge: circular nose plus straight body at a half-angle."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    type: Literal["wedge"]
    nose_radius: float = Field(gt=0.0, description="Nose radius r_n [m]")
    length: float = Field(gt=0.0, description="Axial length from the nose tip [m]")
    half_angle: float = Field(ge=0.0, lt=90.0, description="Body half-angle [deg]")

    def build_body(self) -> BluntedWedge:
        """Build the smooth body."""
        profile = BluntedWedge(
            nose_radius=self.nose_radius,
            length=self.length,
            half_angle=self.half_angle,
        )
        return profile


class ConeConfig(_BodyConfig):
    """Sphere-cone (axisymmetric): the profile is its meridian, the same shape as a wedge."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    type: Literal["cone"]
    nose_radius: float = Field(gt=0.0, description="Nose radius r_n [m]")
    length: float = Field(gt=0.0, description="Axial length from the nose tip [m]")
    half_angle: float = Field(ge=0.0, lt=90.0, description="Cone half-angle [deg]")

    def build_body(self) -> BluntedWedge:
        """Build the smooth meridian profile."""
        profile = BluntedWedge(
            nose_radius=self.nose_radius,
            length=self.length,
            half_angle=self.half_angle,
        )
        return profile


class TangentOgiveConfig(_BodyConfig):
    """Spherically blunted tangent ogive (axisymmetric), optionally followed by a cylinder."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    type: Literal["tangent-ogive"]
    nose_radius: float = Field(gt=0.0, description="Nose radius r_n [m]")
    length: float = Field(
        gt=0.0,
        description="Length of the sharp ogive, tip to base [m]; the blunted body is shorter",
    )
    base_radius: float = Field(gt=0.0, description="Base radius R [m]")
    cylinder_length: float = Field(
        default=0.0, ge=0.0, description="Length of the cylinder after the base [m]; 0 for none"
    )

    def build_body(self) -> BluntedTangentOgive:
        """Build the smooth meridian profile."""
        profile = BluntedTangentOgive(
            nose_radius=self.nose_radius,
            length=self.length,
            base_radius=self.base_radius,
            cylinder_length=self.cylinder_length,
        )
        return profile


class VonKarmanConfig(_BodyConfig):
    """Spherically blunted von Karman ogive (axisymmetric), cut with a flat base."""

    # reject misspelled keys
    model_config = ConfigDict(extra="forbid")

    type: Literal["von-karman"]
    nose_radius: float = Field(gt=0.0, description="Nose radius r_n [m]")
    length: float = Field(
        gt=0.0,
        description="Length of the sharp von Karman body, tip to base [m]; the cut body is shorter",
    )
    base_radius: float = Field(gt=0.0, description="Base radius R of the sharp body [m]")
    cut_length: float | None = Field(
        default=None,
        gt=0.0,
        description="Cut: axial length from the stagnation point [m] (or cut_slope_deg)",
    )
    cut_slope_deg: float | None = Field(
        default=None,
        gt=0.0,
        lt=90.0,
        description="Cut: the contour's slope angle there [deg] (or cut_length)",
    )

    @model_validator(mode="after")
    def _check_one_cut(self) -> VonKarmanConfig:
        """Check the cut is given exactly one way."""

        # check
        if (self.cut_length is None) == (self.cut_slope_deg is None):
            raise ValueError("give exactly one of cut_length and cut_slope_deg")

        return self

    def build_body(self) -> BluntedVonKarman:
        """Build the smooth meridian profile."""
        profile = BluntedVonKarman(
            nose_radius=self.nose_radius,
            length=self.length,
            base_radius=self.base_radius,
            cut_length=self.cut_length,
            cut_slope_deg=self.cut_slope_deg,
        )
        return profile


# the "type" key picks the model; add new geometry models to this union
GeometryConfig = Annotated[
    PlateConfig | WedgeConfig | ConeConfig | TangentOgiveConfig | VonKarmanConfig,
    Field(discriminator="type"),
]
