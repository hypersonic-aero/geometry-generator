"""Public package interface for geometry_generator."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from importlib.metadata import (
    PackageNotFoundError,
    version,
)

from geometry_generator.blunted_tangent_ogive import BluntedTangentOgive
from geometry_generator.blunted_von_karman import BluntedVonKarman
from geometry_generator.blunted_wedge import BluntedWedge
from geometry_generator.moldline import Moldline, sample_moldline
from geometry_generator.perturbation import (
    FourierMode,
    PerturbationMetadata,
    PerturbedProfile,
    WallPerturbation,
)
from geometry_generator.profile import BaseProfile2D, Profile2D, arc_length_at_x
from geometry_generator.writers import write_moldline

# --------------------------------------------------
# resolve package version
# --------------------------------------------------
try:
    __version__ = version("geometry-generator")
except PackageNotFoundError:
    __version__ = "0+unknown"


__all__ = [
    "BaseProfile2D",
    "BluntedTangentOgive",
    "BluntedVonKarman",
    "BluntedWedge",
    "FourierMode",
    "Moldline",
    "PerturbationMetadata",
    "PerturbedProfile",
    "Profile2D",
    "WallPerturbation",
    "__version__",
    "arc_length_at_x",
    "sample_moldline",
    "write_moldline",
]
