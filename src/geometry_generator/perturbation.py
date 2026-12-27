"""Fourier wall perturbation of a body ("wavy wall"), and the perturbed profile.

It depends on numpy and the profile interfaces only, so any body (and any tool that
builds on one: grid generators, post-processing) can use it.

Perturbation
------------
The wall moves along the body's unit normal N(s) by

    h(s, theta) = E(s) * sum_k A_k cos(2 pi s / lambda_k + m_k theta + phi_k)

with s the body's arc length from the stagnation point (so phi_k is the mode's phase
at the stagnation point, not at the start of the waves), theta the azimuth of a body
of revolution (m_k = 0 for an axisymmetric wave), and E(s) an envelope: 0 outside
[s_start, s_end], rising from 0 to 1 over ramp_length after s_start and falling back
to 0 over ramp_length before s_end, each ramp the quintic smoothstep
10 t^3 - 15 t^4 + 6 t^5. h is C2 in s: the wavy wall has continuous slope and
curvature at the onset and the offset.

Perturbed profile
-----------------
PerturbedProfile(base, perturbation) is the curve P(s) = X(s) + h(s) N(s) at one
azimuth. It has the Profile2D methods, with one difference: its parameter s is the
*base body's* arc length, not its own (a wavy wall is longer than its body by about
(A k)^2 / 4 of the wavy length, k = 2 pi / lambda). total_length and junctions are
the body's. Points, tangents, normals and curvature are exact for the wavy curve.
With the body's unit tangent T, normal N and curvature kappa (convex positive, so
T' = -kappa N and N' = kappa T), and primes for d/ds,

    P'  = (1 + kappa h) T + h' N
    P'' = (kappa' h + 2 kappa h') T + (h'' - kappa (1 + kappa h)) N

The curvature of P follows from the cross product of P' and P''. The rate kappa' is
0 on arcs and straight lines and varies on curved contours (von Karman), which is
why the body must be a BaseProfile2D.

Junctions
---------
Where the body's curvature jumps (a nose junction), 1 + kappa h jumps with it: a wall
with h != 0 there would have a small kink, a slope jump of about h h' times the
curvature jump. A perturbation is therefore refused if a body junction lies strictly
inside [s_start, s_end].
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from geometry_generator.profile import BaseProfile2D, check_arc_length


# --------------------------------------------------
# perturbation model
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class FourierMode:
    """One mode of the wall perturbation, A cos(2 pi s / lambda + m theta + phi).

    Attributes:
        amplitude: Amplitude A [m] along the body normal (positive: the wall moves
            into the flow where the cosine is 1).
        wavelength: Wavelength lambda along the body's arc length [m].
        phase: Phase phi [rad] at the stagnation point (s = 0).
        azimuthal_order: Azimuthal wavenumber m (0: axisymmetric).
    """

    amplitude: float
    wavelength: float
    phase: float = 0.0
    azimuthal_order: int = 0

    def __post_init__(self) -> None:
        # validate inputs
        if not math.isfinite(self.amplitude):
            raise ValueError(f"amplitude must be finite, got {self.amplitude}")
        if not self.wavelength > 0.0:
            raise ValueError(f"wavelength must be positive, got {self.wavelength}")
        if not math.isfinite(self.phase):
            raise ValueError(f"phase must be finite, got {self.phase}")

    @property
    def wavenumber(self) -> float:
        """Streamwise wavenumber k = 2 pi / lambda [1/m]."""
        wavenumber = 2.0 * math.pi / self.wavelength
        return wavenumber


@dataclass(frozen=True, slots=True)
class WallPerturbation:
    """Fourier series wall perturbation h(s, theta) over [s_start, s_end] with smooth ramps.

    Attributes:
        modes: Fourier modes.
        s_start: Body arc length where the onset ramp begins (h = 0 before) [m].
        s_end: Body arc length where the offset ramp ends (h = 0 after) [m].
        ramp_length: Arc length of the onset and of the offset [m]; 0 for none (h then
            jumps at the ends unless the modes vanish there).
    """

    modes: tuple[FourierMode, ...]
    s_start: float
    s_end: float
    ramp_length: float

    def __post_init__(self) -> None:
        # validate inputs
        if not self.modes:
            raise ValueError("a wall perturbation needs at least one mode")
        if not 0.0 <= self.s_start < self.s_end:
            raise ValueError(
                f"need 0 <= s_start < s_end, got s_start = {self.s_start}, s_end = {self.s_end}"
            )
        if self.ramp_length < 0.0 or 2.0 * self.ramp_length > self.s_end - self.s_start:
            raise ValueError(
                f"ramp_length must lie in [0, (s_end - s_start) / 2 = "
                f"{0.5 * (self.s_end - self.s_start):.6g}], got {self.ramp_length}"
            )

    # --------------------------------------------------
    # derived quantities
    # --------------------------------------------------
    @property
    def shortest_wavelength(self) -> float:
        """Shortest streamwise wavelength of the modes [m]."""
        shortest = min(mode.wavelength for mode in self.modes)
        return shortest

    @property
    def longest_wavelength(self) -> float:
        """Longest streamwise wavelength of the modes [m]."""
        longest = max(mode.wavelength for mode in self.modes)
        return longest

    @property
    def max_amplitude(self) -> float:
        """Bound on |h|: the sum of the mode amplitudes [m]."""
        bound = sum(abs(mode.amplitude) for mode in self.modes)
        return bound

    @property
    def is_axisymmetric(self) -> bool:
        """True if every mode has azimuthal order 0."""
        axisymmetric = all(mode.azimuthal_order == 0 for mode in self.modes)
        return axisymmetric

    # --------------------------------------------------
    # evaluation
    # --------------------------------------------------
    def envelope(
        self, s: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Envelope E(s) and its first two derivatives in s.

        Args:
            s: Body arc length(s) [m].

        Returns:
            Tuple (E, dE/ds, d2E/ds2) of arrays with the shape of s.
        """

        # convert to float array
        s_arr = np.asarray(s, dtype=float)

        # no ramp: a box, 1 on [s_start, s_end]
        if self.ramp_length == 0.0:
            inside = (s_arr >= self.s_start) & (s_arr <= self.s_end)
            value = inside.astype(float)
            zeros = np.zeros_like(s_arr)
            return value, zeros, zeros

        # onset and offset ramps, each a smoothstep of its own local coordinate
        ramp = self.ramp_length
        up, d_up, dd_up = _smoothstep((s_arr - self.s_start) / ramp)
        down, d_down, dd_down = _smoothstep((self.s_end - s_arr) / ramp)

        # product rule; the offset's local coordinate runs backwards in s
        value = up * down
        first = (d_up * down - up * d_down) / ramp
        second = (dd_up * down - 2.0 * d_up * d_down + up * dd_down) / ramp**2

        return value, first, second

    def height(
        self, s: ArrayLike, theta: ArrayLike = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Wall displacement h and its derivatives at (s, theta).

        Args:
            s: Body arc length(s) [m].
            theta: Azimuth(s) [rad], broadcast against s.

        Returns:
            Tuple (h, dh/ds, d2h/ds2, dh/dtheta) [m, -, 1/m, m], with the broadcast
            shape of s and theta.
        """

        # broadcast s and theta against each other
        s_arr, theta_arr = np.broadcast_arrays(
            np.asarray(s, dtype=float), np.asarray(theta, dtype=float)
        )

        # Fourier series and its derivatives (before the envelope)
        series = np.zeros_like(s_arr)
        d_series = np.zeros_like(s_arr)
        dd_series = np.zeros_like(s_arr)
        dtheta_series = np.zeros_like(s_arr)
        for mode in self.modes:
            k = mode.wavenumber
            argument = k * s_arr + mode.azimuthal_order * theta_arr + mode.phase
            cosine = np.cos(argument)
            sine = np.sin(argument)
            series += mode.amplitude * cosine
            d_series -= mode.amplitude * k * sine
            dd_series -= mode.amplitude * k**2 * cosine
            dtheta_series -= mode.amplitude * mode.azimuthal_order * sine

        # envelope times the series (product rule for the s derivatives)
        value, first, second = self.envelope(s_arr)
        h = value * series
        dh = first * series + value * d_series
        ddh = second * series + 2.0 * first * d_series + value * dd_series
        dh_dtheta = value * dtheta_series

        return h, dh, ddh, dh_dtheta


# --------------------------------------------------
# metadata for meshers
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class PerturbationMetadata:
    """What a mesher needs to know about a wavy wall; the geometry never picks a spacing.

    Attributes:
        s_start: Body arc length where the perturbation starts, ramp included [m]; the
            wall is the smooth body before it.
        s_end: Body arc length where it ends, ramp included [m].
        ramp_length: Length of the onset and of the offset ramp [m].
        shortest_wavelength: Shortest wavelength of the modes [m]: what the wall
            spacing over [s_start, s_end] has to resolve.
        longest_wavelength: Longest wavelength of the modes [m].
        max_amplitude: Bound on |h|, the sum of the mode amplitudes [m].
        axisymmetric: True if every mode has azimuthal order 0.
    """

    s_start: float
    s_end: float
    ramp_length: float
    shortest_wavelength: float
    longest_wavelength: float
    max_amplitude: float
    axisymmetric: bool


# --------------------------------------------------
# perturbed profile
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class PerturbedProfile:
    """A body with its wall moved by h along its normal, at one azimuth.

    Has the Profile2D methods; its parameter s is the base body's arc length.

    Attributes:
        base: The smooth body (a BaseProfile2D: it provides curvature_derivative).
        perturbation: The wall perturbation.
        theta: Azimuth of this meridian [rad] (irrelevant for axisymmetric modes).
    """

    base: BaseProfile2D
    perturbation: WallPerturbation
    theta: float = 0.0

    def __post_init__(self) -> None:
        # validate inputs: the base provides the curvature rate (a perturbed wall doesn't)
        if not hasattr(self.base, "curvature_derivative"):
            raise TypeError(
                f"the base must be a body with curvature_derivative (BaseProfile2D), got "
                f"{type(self.base).__name__}; a perturbed wall can't be perturbed again"
            )

        # check: the perturbation lies on the body
        if self.perturbation.s_end > self.base.total_length:
            raise ValueError(
                f"the perturbation ends at s = {self.perturbation.s_end:.6g} m, past the end "
                f"of the body (s = {self.base.total_length:.6g} m)"
            )

        # check: no junction where h may be non-zero (the base curvature jumps there)
        junctions = np.asarray(self.base.junctions, dtype=float)
        inside = (junctions > self.perturbation.s_start) & (junctions < self.perturbation.s_end)
        if np.any(inside):
            s_junction = float(junctions[inside][0])
            raise ValueError(
                f"the perturbation (s = {self.perturbation.s_start:.6g} to "
                f"{self.perturbation.s_end:.6g} m) contains the body junction at "
                f"s = {s_junction:.6g} m, where the body's curvature jumps; the wall would "
                "get a kink there. Start or end the perturbation at the junction instead"
            )

    # --------------------------------------------------
    # derived geometry
    # --------------------------------------------------
    @property
    def total_length(self) -> float:
        """Arc length of the base body (the parameter range)."""
        total = self.base.total_length
        return total

    @property
    def junctions(self) -> NDArray[np.float64]:
        """The base body's junctions."""
        junctions = self.base.junctions
        return junctions

    @property
    def metadata(self) -> PerturbationMetadata:
        """The perturbed range and the scales a mesher has to resolve."""
        perturbation = self.perturbation
        metadata = PerturbationMetadata(
            s_start=perturbation.s_start,
            s_end=perturbation.s_end,
            ramp_length=perturbation.ramp_length,
            shortest_wavelength=perturbation.shortest_wavelength,
            longest_wavelength=perturbation.longest_wavelength,
            max_amplitude=perturbation.max_amplitude,
            axisymmetric=perturbation.is_axisymmetric,
        )
        return metadata

    # --------------------------------------------------
    # public evaluation methods
    # --------------------------------------------------
    def height(self, s: ArrayLike) -> NDArray[np.float64]:
        """Return the wall displacement h along the body normal at body arc length s [m]."""

        # validate inputs (round-off at the ends clipped, as for the body)
        s_arr = check_arc_length(s, self.total_length)

        # displacement at this azimuth
        h, _, _, _ = self.perturbation.height(s_arr, self.theta)

        return h

    def point(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the wavy wall's coordinates at body arc length s.

        Args:
            s: Body arc length(s) in [0, total_length].

        Returns:
            Tuple (x, y) of arrays with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # body point and normal (validate s)
        x_body, y_body = self.base.point(s)
        nx_body, ny_body = self.base.normal(s)

        # move along the body normal by h
        h, _, _, _ = self.perturbation.height(s, self.theta)
        x = x_body + h * nx_body
        y = y_body + h * ny_body

        return x, y

    def tangent(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the wavy wall's unit tangent at body arc length s (towards increasing s).

        Args:
            s: Body arc length(s) in [0, total_length].

        Returns:
            Tuple (tx, ty) of arrays with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # P' = a T + b N in the body's frame
        a, b, _, _ = self._frame_derivatives(s)
        tx_body, ty_body = self.base.tangent(s)
        nx_body, ny_body = self.base.normal(s)

        # normalize
        norm = np.hypot(a, b)
        tx = (a * tx_body + b * nx_body) / norm
        ty = (a * ty_body + b * ny_body) / norm

        return tx, ty

    def normal(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the wavy wall's unit normal (into the flow) at body arc length s.

        The normal is the tangent rotated by +90 degrees, (nx, ny) = (-ty, tx).

        Args:
            s: Body arc length(s) in [0, total_length].

        Returns:
            Tuple (nx, ny) of arrays with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # build from the tangent (validates s)
        tx, ty = self.tangent(s)

        # rotate by +90 degrees
        nx = -ty
        ny = tx

        return nx, ny

    def curvature(self, s: ArrayLike) -> NDArray[np.float64]:
        """Return the wavy wall's curvature (positive where convex) at body arc length s.

        Args:
            s: Body arc length(s) in [0, total_length].

        Returns:
            Array of curvatures [1/m] with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # P' = a T + b N and P'' = c T + d N in the body's (right-handed) frame
        a, b, c, d = self._frame_derivatives(s)

        # convex positive: minus the counter-clockwise curvature (P' x P'') / |P'|^3
        kappa = -(a * d - b * c) / np.hypot(a, b) ** 3

        return kappa

    # --------------------------------------------------
    # private helpers
    # --------------------------------------------------
    def _frame_derivatives(
        self, s: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Components of P' = a T + b N and P'' = c T + d N in the body's frame."""

        # body curvature and its rate (validate s), displacement and its derivatives
        kappa = self.base.curvature(s)
        dkappa = self.base.curvature_derivative(s)
        h, dh, ddh, _ = self.perturbation.height(s, self.theta)

        # P' = (1 + kappa h) T + h' N
        a = 1.0 + kappa * h
        b = dh

        # P'' = (kappa' h + 2 kappa h') T + (h'' - kappa (1 + kappa h)) N
        c = dkappa * h + 2.0 * kappa * dh
        d = ddh - kappa * a

        return a, b, c, d


# --------------------------------------------------
# helpers
# --------------------------------------------------
def _smoothstep(
    t: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Quintic smoothstep S(t) = 10 t^3 - 15 t^4 + 6 t^5 on [0, 1], clamped, and S', S''.

    S, S' and S'' are 0 at t = 0 and S = 1, S' = S'' = 0 at t = 1: a C2 step.
    """

    # clamp to [0, 1]; the derivatives vanish outside
    t_clip = np.clip(t, 0.0, 1.0)
    inside = (t > 0.0) & (t < 1.0)

    # value and derivatives
    value = t_clip**3 * (10.0 - 15.0 * t_clip + 6.0 * t_clip**2)
    first = np.where(inside, 30.0 * t_clip**2 * (1.0 - t_clip) ** 2, 0.0)
    second = np.where(inside, 60.0 * t_clip * (1.0 - t_clip) * (1.0 - 2.0 * t_clip), 0.0)

    return value, first, second
