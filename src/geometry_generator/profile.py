"""Common interface for 2D body profiles parametrized by arc length."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

# --------------------------------------------------
# constants
# --------------------------------------------------

# relative tolerance for accepting arc lengths just outside [0, total_length]
# (round-off from computing s in the caller, e.g. np.linspace(0, total_length, n))
_ARC_LENGTH_RTOL = 1.0e-12

# bisection steps for arc_length_at_x: each halves the bracket, so 100 steps take
# any profile length down past double-precision round-off
_BISECTION_STEPS = 100


# --------------------------------------------------
# profile interface
# --------------------------------------------------
class Profile2D(Protocol):
    """Exact 2D body profile parametrized by arc length s.

    The arc length runs from s = 0 at the stagnation point along the surface to
    s = total_length at the downstream end. All methods are vectorized: they take
    a scalar or an array of s values and return arrays of the same shape.

    The profile carries no point distribution. Sampling the surface is left to
    the grid generator.

    A perturbed (wavy) wall, PerturbedProfile, keeps its smooth body's arc length as
    its parameter: s then runs over the body, not along the wavy wall itself.
    """

    @property
    def total_length(self) -> float:
        """Arc length of the whole profile."""
        ...

    @property
    def junctions(self) -> NDArray[np.float64]:
        """Arc lengths where the profile's pieces meet (interior junctions only)."""
        ...

    def point(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the surface coordinates (x, y) at arc length s."""
        ...

    def tangent(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the unit tangent (tx, ty) at s, pointing towards increasing s."""
        ...

    def normal(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the unit normal (nx, ny) at s, pointing away from the body into the flow."""
        ...

    def curvature(self, s: ArrayLike) -> NDArray[np.float64]:
        """Return the surface curvature at s (positive where the surface is convex)."""
        ...


class BaseProfile2D(Profile2D, Protocol):
    """A smooth body that a wall perturbation can be laid on: Profile2D plus d(kappa)/ds.

    Moving the wall by h(s) along the normal gives a curve whose curvature depends
    on how the body's curvature kappa changes along s (PerturbedProfile). Every body
    in this package provides that rate: 0 on its circular arcs and straight lines,
    analytic on curved contours such as the von Karman ogive. At a junction the
    upstream piece's value is returned, as for the curvature.

    A perturbed wall is a Profile2D but not a BaseProfile2D: it can't be perturbed
    again (that would need the second derivative of its curvature).
    """

    def curvature_derivative(self, s: ArrayLike) -> NDArray[np.float64]:
        """Return the rate of change of the curvature along the wall, d(kappa)/ds [1/m^2]."""
        ...


# --------------------------------------------------
# shared helpers for profile implementations
# --------------------------------------------------
def check_arc_length(s: ArrayLike, total_length: float) -> NDArray[np.float64]:
    """Convert s to a float array and check that it lies in [0, total_length].

    Values within a round-off tolerance outside the range are clipped onto it.

    Args:
        s: Arc length(s).
        total_length: Arc length of the whole profile.

    Returns:
        Float array of arc lengths, clipped onto [0, total_length].

    Raises:
        ValueError: If any s lies outside [0, total_length] by more than round-off.
    """

    # convert to float array
    s_arr = np.asarray(s, dtype=float)

    # check range with a small round-off tolerance
    total = total_length
    tol = _ARC_LENGTH_RTOL * total
    if np.any(s_arr < -tol) or np.any(s_arr > total + tol):
        raise ValueError(
            f"arc length must lie in [0, {total}], got values in [{s_arr.min()}, {s_arr.max()}]"
        )

    # clip round-off onto the valid range
    s_clipped = np.clip(s_arr, 0.0, total)

    return s_clipped


def arc_length_at_x(profile: Profile2D, x: ArrayLike) -> NDArray[np.float64]:
    """Arc length where the profile reaches the axial position x.

    The profile's x must grow along s, from the stagnation point to the end; that
    holds for every body in this package (the wall never turns back upstream).
    Bisection on [0, total_length], to round-off.

    Args:
        profile: Body profile.
        x: Axial position(s) [m], between the stagnation point and the end of the profile.

    Returns:
        Arc length(s) [m] with the shape of x.

    Raises:
        ValueError: If an x lies outside the profile's axial extent.
    """

    # validate inputs: x within the profile's axial extent (with round-off tolerance)
    x_arr = np.asarray(x, dtype=float)
    s_total = profile.total_length
    x_first = float(profile.point(0.0)[0])
    x_last = float(profile.point(s_total)[0])
    tol = _ARC_LENGTH_RTOL * max(abs(x_last), 1.0)
    if np.any(x_arr < x_first - tol) or np.any(x_arr > x_last + tol):
        raise ValueError(
            f"x must lie between {x_first} and {x_last} (the profile's axial extent), "
            f"got values in [{x_arr.min()}, {x_arr.max()}]"
        )

    # bisection for every x at once: keep s_lo below and s_hi at or above the target
    s_lo = np.zeros_like(x_arr)
    s_hi = np.full_like(x_arr, s_total)
    for _ in range(_BISECTION_STEPS):
        s_mid = 0.5 * (s_lo + s_hi)
        x_mid, _ = profile.point(s_mid)
        below = x_mid < x_arr
        s_lo = np.where(below, s_mid, s_lo)
        s_hi = np.where(below, s_hi, s_mid)
    s_found = 0.5 * (s_lo + s_hi)

    # the ends exactly (no round-off from the search)
    s_found = np.where(x_arr >= x_last, s_total, s_found)
    s_found = np.where(x_arr <= x_first, 0.0, s_found)

    return s_found


def check_sharp_profile_inputs(x_tip: float, x_end: float, n_points: int) -> None:
    """Check that a sharp profile runs downstream from its tip with at least two points.

    Args:
        x_tip: x position of the sharp tip [m].
        x_end: Downstream end [m].
        n_points: Number of points.

    Raises:
        ValueError: If x_end doesn't lie past the tip, or n_points < 2.
    """
    if not math.isfinite(x_end) or x_end <= x_tip:
        raise ValueError(f"x_end must lie past the sharp tip (x = {x_tip:.6g}), got {x_end}")
    if n_points < 2:
        raise ValueError(f"n_points must be at least 2, got {n_points}")
