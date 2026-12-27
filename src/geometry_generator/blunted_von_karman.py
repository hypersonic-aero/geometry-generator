"""2D spherically blunted von Karman ogive, cut with a flat base (upper half only).

The profile is the meridian of an axisymmetric body: a spherical nose tangent to a
von Karman contour (the Haack series with C = 0), which ends where the body is cut
by a flat base. The base face, from the cut down to the axis, is not part of the
wall.

Sharp body (the definition length and base_radius refer to)
-----------------------------------------------------------
The sharp von Karman ogive of length L and base radius R, with X the axial distance
from its sharp tip, is written with the parameter theta = arccos(1 - 2 X / L):

    X(theta) = L (1 - cos theta) / 2
    r(theta) = (R / sqrt(pi)) sqrt(g(theta)),   g(theta) = theta - sin(2 theta) / 2

theta runs from 0 at the tip to pi at the sharp base X = L, where r = R and the slope
is 0. In theta every derivative is explicit; with g' = 2 sin^2(theta),

    X' = (L / 2) sin(theta),   r' = (R / sqrt(pi)) sin^2(theta) / sqrt(g),

and the slope is m = dr/dX = r' / X'. The higher derivatives are in _SharpVonKarman.
Near the sharp base the contour behaves like r = R - const (L - X)^(3/2): its
curvature grows without bound there, so the body must be cut ahead of the base.

Blunting
--------
A sphere of radius r_n, centred on the axis at X_c, tangent to the contour from
inside. At the tangency point (X_t, r_t) the contour's normal passes through the
centre:

    r_t sqrt(1 + m_t^2) = r_n,     X_c = X_t + r_t m_t

The left-hand side rises from 0 at the tip, overshoots R, and comes back down to R at
the base. A nose with r_n < R therefore touches the contour at exactly one point, on
the rising part. The blunted body's stagnation point lies at X_c - r_n, that far
behind the sharp tip.

Cut
---
The body ends at the plane X = X_cut, given either as the axial length from the
stagnation point (cut_length) or as the contour's slope angle there (cut_slope_deg);
give exactly one. The cut must lie between the tangency point and the sharp base.
from_cut_radius builds the body the other way round: from where the body is cut and
its radius there, it finds the length of the sharp body.

Coordinates
-----------
- origin at the stagnation point, x downstream, y up (y is the radius):
  x = X - (X_c - r_n), so the sharp tip lies at x = -(X_c - r_n)
- nose: circular arc with centre (r_n, 0). Its polar angle phi is measured from the
  stagnation point and runs from 0 to phi_j = 90 deg - delta_t, with
  delta_t = arctan(m_t) the contour's slope angle at the tangency point
- contour: theta from theta_t (tangency point) to theta_cut (the cut)

Arc length s runs from 0 at the stagnation point, around the nose (s_j = r_n phi_j),
along the contour to the cut (s = total_length). Along the contour s has no closed
form in theta. A table of the contour's arc length S(theta) is built once
(Gauss-Legendre on every panel); S at any theta is the table value at the panel start
plus one Gauss-Legendre panel to theta (exact to round-off); theta(S) comes from
Newton's method, started from the table.

At the nose/contour junction position and slope are continuous; the curvature jumps
from 1 / r_n to the contour's value. At the junction itself the curvature and its
rate along s are reported as the nose values, as for the other bodies.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from geometry_generator.profile import check_arc_length, check_sharp_profile_inputs

# --------------------------------------------------
# constants
# --------------------------------------------------

# below this theta, g(theta) = theta - sin(2 theta) / 2 comes from its Taylor series:
# the two terms cancel down to theta^3 near the tip, the series keeps full precision
_SERIES_THETA = 0.05

# arc-length table along the contour: panels graded towards the tangency point, where
# the contour bends fastest for a small nose, and Gauss-Legendre nodes per panel
_TABLE_PANELS = 2000
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(12)

# Newton steps for theta(S); the table's linear interpolation is close enough for
# quadratic convergence to reach round-off in fewer steps than this
_NEWTON_STEPS = 6

# scan points for the tangency point, graded towards the sharp tip
_TANGENCY_SCAN_POINTS = 2000

# bisection: at most this many halvings (each root reaches round-off well before)
_BISECTION_STEPS = 200


# --------------------------------------------------
# sharp contour
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class _SharpVonKarman:
    """The sharp von Karman contour (X(theta), r(theta)) and its theta derivatives.

    X is the axial distance from the sharp tip, r the radius. All methods take a
    scalar or an array of theta in (0, pi] and return arrays of the same shape.

    Attributes:
        length: Length L of the sharp body [m].
        base_radius: Base radius R [m].
    """

    length: float
    base_radius: float

    # --------------------------------------------------
    # contour and its derivatives
    # --------------------------------------------------
    def g(self, theta: ArrayLike) -> NDArray[np.float64]:
        """g(theta) = theta - sin(2 theta) / 2, so that r = (R / sqrt(pi)) sqrt(g)."""

        # convert to float array
        theta = np.asarray(theta, dtype=float)

        # direct formula (its two terms cancel down to theta^3 near the tip)
        direct = theta - 0.5 * np.sin(2.0 * theta)

        # Taylor series near the tip:
        # 2/3 t^3 - 2/15 t^5 + 4/315 t^7 - 2/2835 t^9 + 4/155925 t^11
        t2 = theta * theta
        bracket = 2.0 / 2835.0 - t2 * 4.0 / 155925.0
        bracket = 4.0 / 315.0 - t2 * bracket
        bracket = 2.0 / 15.0 - t2 * bracket
        bracket = 2.0 / 3.0 - t2 * bracket
        series = theta**3 * bracket

        # pick per theta
        g_value = np.where(theta < _SERIES_THETA, series, direct)

        return g_value

    def position(self, theta: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(X, r): axial distance from the sharp tip and radius."""

        # X = L (1 - cos theta) / 2, r = (R / sqrt(pi)) sqrt(g)
        theta = np.asarray(theta, dtype=float)
        x_sharp = 0.5 * self.length * (1.0 - np.cos(theta))
        radius = self.base_radius / math.sqrt(math.pi) * np.sqrt(self.g(theta))

        return x_sharp, radius

    def first(self, theta: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(X', r'): first derivatives in theta."""

        # X' = (L / 2) sin(theta), r' = c sin^2(theta) / sqrt(g), c = R / sqrt(pi)
        theta = np.asarray(theta, dtype=float)
        c = self.base_radius / math.sqrt(math.pi)
        sine = np.sin(theta)
        dx = 0.5 * self.length * sine
        dr = c * sine**2 / np.sqrt(self.g(theta))

        return dx, dr

    def second(self, theta: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(X'', r''): second derivatives in theta."""

        # X'' = (L / 2) cos(theta)
        # r'' = c (sin(2 theta) / g^(1/2) - sin^4(theta) / g^(3/2))
        theta = np.asarray(theta, dtype=float)
        c = self.base_radius / math.sqrt(math.pi)
        sine = np.sin(theta)
        g_value = self.g(theta)
        ddx = 0.5 * self.length * np.cos(theta)
        ddr = c * (np.sin(2.0 * theta) / np.sqrt(g_value) - sine**4 / g_value**1.5)

        return ddx, ddr

    def third(self, theta: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(X''', r'''): third derivatives in theta (for the rate of the curvature)."""

        # X''' = -(L / 2) sin(theta)
        # r''' = c (2 cos(2 theta) / g^(1/2) - 6 sin^3(theta) cos(theta) / g^(3/2)
        #           + 3 sin^6(theta) / g^(5/2))
        theta = np.asarray(theta, dtype=float)
        c = self.base_radius / math.sqrt(math.pi)
        sine = np.sin(theta)
        cosine = np.cos(theta)
        g_value = self.g(theta)
        dddx = -0.5 * self.length * sine
        term_1 = 2.0 * np.cos(2.0 * theta) / np.sqrt(g_value)
        term_2 = -6.0 * sine**3 * cosine / g_value**1.5
        term_3 = 3.0 * sine**6 / g_value**2.5
        dddr = c * (term_1 + term_2 + term_3)

        return dddx, dddr

    # --------------------------------------------------
    # derived quantities
    # --------------------------------------------------
    def speed(self, theta: ArrayLike) -> NDArray[np.float64]:
        """|d(X, r)/d(theta)|: arc length per unit theta."""

        dx, dr = self.first(theta)
        speed = np.hypot(dx, dr)

        return speed

    def slope(self, theta: ArrayLike) -> NDArray[np.float64]:
        """Contour slope m = dr/dX = r' / X' (with the common sin(theta) cancelled)."""

        # m = (2 c / L) sin(theta) / sqrt(g): no 0 / 0 at the sharp base
        theta = np.asarray(theta, dtype=float)
        c = self.base_radius / math.sqrt(math.pi)
        slope = 2.0 * c / self.length * np.sin(theta) / np.sqrt(self.g(theta))

        return slope

    def curvature(self, theta: ArrayLike) -> NDArray[np.float64]:
        """Curvature, positive where convex: -(X' r'' - r' X'') / |(X', r')|^3."""

        # cross product of the first two derivatives; the contour turns clockwise
        # (towards the axis), so its convex curvature is the negative of it
        dx, dr = self.first(theta)
        ddx, ddr = self.second(theta)
        speed = np.hypot(dx, dr)
        cross = dx * ddr - dr * ddx
        kappa = -cross / speed**3

        return kappa

    def curvature_rate(self, theta: ArrayLike) -> NDArray[np.float64]:
        """Rate of the curvature along the arc length, d(kappa)/ds = (d(kappa)/d(theta)) / speed."""

        # derivatives in theta
        dx, dr = self.first(theta)
        ddx, ddr = self.second(theta)
        dddx, dddr = self.third(theta)
        speed = np.hypot(dx, dr)
        cross = dx * ddr - dr * ddx

        # d(kappa)/d(theta) for kappa = -cross / speed^3: d(cross)/d(theta) is
        # X' r''' - r' X''' and d(speed)/d(theta) is (X' X'' + r' r'') / speed
        dcross = dx * dddr - dr * dddx
        dkappa_dtheta = -dcross / speed**3 + 3.0 * cross * (dx * ddx + dr * ddr) / speed**5

        # per unit arc length
        dkappa_ds = dkappa_dtheta / speed

        return dkappa_ds

    def theta_at(self, x_sharp: ArrayLike) -> NDArray[np.float64]:
        """theta where the contour reaches X (axial distance from the sharp tip)."""

        # invert X = L (1 - cos theta) / 2 (clipped to the body against round-off)
        ratio = 1.0 - 2.0 * np.asarray(x_sharp, dtype=float) / self.length
        theta = np.arccos(np.clip(ratio, -1.0, 1.0))

        return theta

    # --------------------------------------------------
    # blunting
    # --------------------------------------------------
    def tangency_theta(self, nose_radius: float) -> float:
        """theta of the point where a nose sphere of radius r_n touches the contour.

        The sphere sits on the axis, tangent from inside: the contour point whose
        normal reaches the axis at distance r_n, r sqrt(1 + m^2) = r_n. That quantity
        rises from 0 at the tip, overshoots R and settles back to R at the base, so
        for r_n < R it reaches r_n once, on the rising part. A graded scan brackets
        that first crossing, bisection refines it.

        Args:
            nose_radius: Nose radius r_n [m], smaller than the base radius.

        Returns:
            theta_t.

        Raises:
            ValueError: If no crossing is found (a nose too small for the scan to
                resolve, or not smaller than the base radius).
        """

        # distance along the normal from the contour to the axis, minus r_n
        def normal_reach(theta: ArrayLike) -> NDArray[np.float64]:
            _, radius = self.position(theta)
            reach = radius * np.sqrt(1.0 + self.slope(theta) ** 2) - nose_radius
            return reach

        # scan, graded towards the tip (a small nose touches close to it)
        fraction = np.arange(1, _TANGENCY_SCAN_POINTS) / _TANGENCY_SCAN_POINTS
        theta_scan = math.pi * fraction**2
        reach_scan = normal_reach(theta_scan)

        # check: a crossing inside the scan
        reached = np.flatnonzero(reach_scan >= 0.0)
        if reached.size == 0 or reached[0] == 0:
            raise ValueError(
                f"no tangency point for nose_radius = {nose_radius} (it must be smaller than "
                f"base_radius = {self.base_radius}, and not so small that it touches the "
                f"contour within theta = {theta_scan[0]:.3g} of the tip)"
            )

        # refine the first crossing
        first = int(reached[0])
        theta_t = _bisect(
            lambda theta: float(normal_reach(theta)), theta_scan[first - 1], theta_scan[first]
        )

        return theta_t

    def stagnation_x(self, theta_t: float, nose_radius: float) -> float:
        """X of the blunted body's stagnation point: X_c - r_n, with X_c = X_t + r_t m_t."""

        # nose centre on the axis, where the contour's normal at the tangency point meets it
        x_tangency, r_tangency = self.position(theta_t)
        x_centre = float(x_tangency) + float(r_tangency) * float(self.slope(theta_t))

        # the sphere's front
        x_stagnation = x_centre - nose_radius

        return x_stagnation


# --------------------------------------------------
# blunted von Karman profile
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class BluntedVonKarman:
    """Spherical nose, von Karman contour, flat base at a cut; upper half, by arc length.

    Attributes:
        nose_radius: Nose radius r_n [m], smaller than base_radius.
        length: Length L of the sharp von Karman body, tip to base [m]; the blunted,
            cut body is shorter.
        base_radius: Base radius R of the sharp body [m].
        cut_length: Where the body is cut: the axial length from the stagnation point
            [m]. None when cut_slope_deg gives the cut.
        cut_slope_deg: Where the body is cut: the contour's slope angle there [deg].
            None when cut_length gives the cut. Give exactly one of the two.
    """

    nose_radius: float
    length: float
    base_radius: float
    cut_length: float | None = None
    cut_slope_deg: float | None = None

    # derived once in __post_init__ (the class is frozen: set there with object.__setattr__)
    _contour: _SharpVonKarman = field(init=False, repr=False, compare=False)
    _theta_tangency: float = field(init=False, repr=False, compare=False)
    _theta_cut: float = field(init=False, repr=False, compare=False)
    _stagnation_x: float = field(init=False, repr=False, compare=False)
    _table_theta: NDArray[np.float64] = field(init=False, repr=False, compare=False)
    _table_arc: NDArray[np.float64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # validate inputs
        if self.nose_radius <= 0.0:
            raise ValueError(f"nose_radius must be positive, got {self.nose_radius}")
        if self.base_radius <= 0.0:
            raise ValueError(f"base_radius must be positive, got {self.base_radius}")
        if self.length <= 0.0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.nose_radius >= self.base_radius:
            raise ValueError(
                f"nose_radius ({self.nose_radius}) must be smaller than base_radius "
                f"({self.base_radius})"
            )
        if (self.cut_length is None) == (self.cut_slope_deg is None):
            raise ValueError("give exactly one of cut_length and cut_slope_deg")

        # sharp contour, the nose's tangency point on it, and the stagnation point
        contour = _SharpVonKarman(length=self.length, base_radius=self.base_radius)
        theta_tangency = contour.tangency_theta(self.nose_radius)
        stagnation_x = contour.stagnation_x(theta_tangency, self.nose_radius)

        # the cut, between the tangency point and the sharp base
        theta_cut = self._find_cut(contour, theta_tangency, stagnation_x)

        # arc-length table along the contour, panels graded towards the tangency point
        fraction = np.linspace(0.0, 1.0, _TABLE_PANELS + 1)
        table_theta = theta_tangency + (theta_cut - theta_tangency) * fraction**2
        table_theta[-1] = theta_cut
        panel_arcs = _gauss_legendre(contour.speed, table_theta[:-1], table_theta[1:])
        table_arc = np.concatenate([[0.0], np.cumsum(panel_arcs)])

        # store (frozen dataclass)
        object.__setattr__(self, "_contour", contour)
        object.__setattr__(self, "_theta_tangency", theta_tangency)
        object.__setattr__(self, "_theta_cut", theta_cut)
        object.__setattr__(self, "_stagnation_x", stagnation_x)
        object.__setattr__(self, "_table_theta", table_theta)
        object.__setattr__(self, "_table_arc", table_arc)

    # --------------------------------------------------
    # construction from the cut
    # --------------------------------------------------
    @classmethod
    def from_cut_radius(
        cls, nose_radius: float, base_radius: float, cut_length: float, cut_radius: float
    ) -> BluntedVonKarman:
        """The body whose radius is cut_radius at cut_length: solves for the sharp length L.

        A body known by its nose, its base radius and where and how wide it is cut
        defines the sharp body it was cut from. A longer sharp body is more slender,
        so the radius at a fixed distance from the stagnation point falls as L grows;
        bisection on L finds the one that matches.

        Args:
            nose_radius: Nose radius r_n [m], smaller than base_radius.
            base_radius: Base radius R of the sharp body [m].
            cut_length: Axial length from the stagnation point to the cut [m].
            cut_radius: Radius of the body at the cut [m], between 0 and R.

        Returns:
            The body, cut at cut_length.

        Raises:
            ValueError: If an input is out of range.
        """

        # validate inputs
        if cut_length <= 0.0:
            raise ValueError(f"cut_length must be positive, got {cut_length}")
        if not 0.0 < cut_radius < base_radius:
            raise ValueError(
                f"cut_radius must lie between 0 and base_radius ({base_radius}), got {cut_radius}"
            )
        if not 0.0 < nose_radius < base_radius:
            raise ValueError(
                f"nose_radius must lie between 0 and base_radius ({base_radius}), got {nose_radius}"
            )

        # radius at the cut for a sharp body of length L (R once the cut lies past its base)
        def radius_at_cut(length: float) -> float:
            contour = _SharpVonKarman(length=length, base_radius=base_radius)
            theta_t = contour.tangency_theta(nose_radius)
            x_cut = contour.stagnation_x(theta_t, nose_radius) + cut_length
            if x_cut >= length:
                return base_radius
            _, radius = contour.position(contour.theta_at(x_cut))
            return float(radius)

        # bracket: L = cut_length is too short (the cut lies past its base, radius R);
        # double L until the radius at the cut drops below cut_radius
        lower = cut_length
        upper = 2.0 * cut_length
        while radius_at_cut(upper) >= cut_radius:
            lower = upper
            upper = 2.0 * upper

        # solve
        length = _bisect(lambda length: radius_at_cut(length) - cut_radius, lower, upper)

        # build
        body = cls(
            nose_radius=nose_radius, length=length, base_radius=base_radius, cut_length=cut_length
        )
        return body

    # --------------------------------------------------
    # derived geometry
    # --------------------------------------------------
    @property
    def tangency_angle(self) -> float:
        """Contour slope angle delta_t [rad] where the nose meets the contour."""
        delta_t = math.atan(float(self._contour.slope(self._theta_tangency)))
        return delta_t

    @property
    def junction_angle(self) -> float:
        """Polar angle phi_j = 90 deg - delta_t [rad] where the nose meets the contour."""
        phi_junction = 0.5 * math.pi - self.tangency_angle
        return phi_junction

    @property
    def junction_arc_length(self) -> float:
        """Arc length s_j = r_n phi_j where the nose meets the contour."""
        s_junction = self.nose_radius * self.junction_angle
        return s_junction

    @property
    def junction_point(self) -> tuple[float, float]:
        """Coordinates (x_j, y_j) of the tangency point between nose and contour."""
        x_sharp, radius = self._contour.position(self._theta_tangency)
        x_junction = float(x_sharp) - self._stagnation_x
        return x_junction, float(radius)

    @property
    def sharp_tip_x(self) -> float:
        """x position of the sharp tip, -(X_c - r_n) (upstream of the stagnation point)."""
        x_tip = -self._stagnation_x
        return x_tip

    @property
    def cut_point(self) -> tuple[float, float]:
        """Coordinates (x_cut, r_cut) where the contour meets the flat base."""
        x_sharp, radius = self._contour.position(self._theta_cut)
        x_cut = float(x_sharp) - self._stagnation_x
        return x_cut, float(radius)

    @property
    def cut_angle(self) -> float:
        """Contour slope angle at the cut [rad]."""
        angle = math.atan(float(self._contour.slope(self._theta_cut)))
        return angle

    @property
    def total_length(self) -> float:
        """Arc length of the wall, from the stagnation point to the cut."""
        total = self.junction_arc_length + float(self._table_arc[-1])
        return total

    @property
    def junctions(self) -> NDArray[np.float64]:
        """Arc lengths where the pieces meet: the nose/contour junction (the wall ends at the cut)."""
        junctions = np.array([self.junction_arc_length])
        return junctions

    # --------------------------------------------------
    # public evaluation methods
    # --------------------------------------------------
    def point(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the surface coordinates at arc length s.

        Args:
            s: Arc length(s) in [0, total_length].

        Returns:
            Tuple (x, y) of arrays with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # validate inputs
        s_arr = check_arc_length(s, self.total_length)
        r_n = self.nose_radius
        on_nose, phi, theta = self._locate(s_arr)

        # nose: circular arc around (r_n, 0)
        x_nose = r_n - r_n * np.cos(phi)
        y_nose = r_n * np.sin(phi)

        # contour: the sharp contour, shifted to the stagnation point
        x_sharp, y_contour = self._contour.position(theta)
        x_contour = x_sharp - self._stagnation_x

        # pick the piece each s belongs to
        x = np.where(on_nose, x_nose, x_contour)
        y = np.where(on_nose, y_nose, y_contour)

        return x, y

    def tangent(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the unit tangent at arc length s, pointing towards increasing s.

        Args:
            s: Arc length(s) in [0, total_length].

        Returns:
            Tuple (tx, ty) of arrays with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # validate inputs
        s_arr = check_arc_length(s, self.total_length)
        on_nose, phi, theta = self._locate(s_arr)

        # nose: derivative of (r_n - r_n cos(phi), r_n sin(phi)) w.r.t. s
        tx_nose = np.sin(phi)
        ty_nose = np.cos(phi)

        # contour: (X', r') normalized
        dx, dr = self._contour.first(theta)
        speed = np.hypot(dx, dr)
        tx_contour = dx / speed
        ty_contour = dr / speed

        # pick the piece each s belongs to
        tx = np.where(on_nose, tx_nose, tx_contour)
        ty = np.where(on_nose, ty_nose, ty_contour)

        return tx, ty

    def normal(self, s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the unit normal at arc length s, pointing away from the body into the flow.

        The normal is the tangent rotated by +90 degrees, (nx, ny) = (-ty, tx).

        Args:
            s: Arc length(s) in [0, total_length].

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
        """Return the surface curvature at arc length s.

        Curvature is 1 / r_n on the nose and the contour's (convex, positive, growing
        towards the base) behind it. At the junction the nose value is returned.

        Args:
            s: Arc length(s) in [0, total_length].

        Returns:
            Array of curvatures [1/m] with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # validate inputs
        s_arr = check_arc_length(s, self.total_length)
        on_nose, _, theta = self._locate(s_arr)

        # nose: constant; contour: from the theta derivatives
        kappa_contour = self._contour.curvature(theta)
        kappa = np.where(on_nose, 1.0 / self.nose_radius, kappa_contour)

        return kappa

    def curvature_derivative(self, s: ArrayLike) -> NDArray[np.float64]:
        """Return the rate of change of the curvature along the wall, d(kappa)/ds.

        0 on the nose (constant curvature), the contour's rate behind it (from the
        theta derivatives up to the third). At the junction the nose value is returned.

        Args:
            s: Arc length(s) in [0, total_length].

        Returns:
            Array of rates [1/m^2] with the shape of s.

        Raises:
            ValueError: If any s lies outside [0, total_length].
        """

        # validate inputs
        s_arr = check_arc_length(s, self.total_length)
        on_nose, _, theta = self._locate(s_arr)

        # nose: constant curvature; contour: from the theta derivatives
        rate_contour = self._contour.curvature_rate(theta)
        dkappa_ds = np.where(on_nose, 0.0, rate_contour)

        return dkappa_ds

    def sharp_profile(
        self, x_end: float, n_points: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The sharp von Karman ogive the blunted body follows, from its tip.

        The whole sharp contour, not cut. Past the sharp base the profile continues as
        the cylinder of the base radius (the contour's slope is 0 there), as for the
        tangent ogive.

        Args:
            x_end: Downstream end [m], past the sharp tip (sharp_tip_x).
            n_points: Points, evenly spaced in x.

        Returns:
            Tuple (x, y) of arrays, with y = 0 at the tip.

        Raises:
            ValueError: If x_end doesn't lie past the tip, or n_points < 2.
        """

        # validate inputs
        x_tip = self.sharp_tip_x
        check_sharp_profile_inputs(x_tip, x_end, n_points)

        # contour from the tip to the sharp base, the base radius past it
        x = np.linspace(x_tip, x_end, n_points)
        x_sharp = np.minimum(x - x_tip, self.length)
        _, y = self._contour.position(self._contour.theta_at(x_sharp))

        # the tip lies on the axis (rounding would leave a tiny y there)
        y[0] = 0.0

        return x, y

    # --------------------------------------------------
    # private helpers
    # --------------------------------------------------
    def _find_cut(
        self, contour: _SharpVonKarman, theta_tangency: float, stagnation_x: float
    ) -> float:
        """theta at the cut, from cut_length or cut_slope_deg.

        Raises:
            ValueError: If the cut doesn't lie between the tangency point and the
                sharp base.
        """

        # cut given as a length from the stagnation point
        if self.cut_length is not None:
            x_tangency, _ = contour.position(theta_tangency)
            x_cut = stagnation_x + self.cut_length
            if not float(x_tangency) < x_cut < self.length:
                raise ValueError(
                    f"cut_length must put the cut between the nose junction "
                    f"(x = {float(x_tangency) - stagnation_x:.6g} m) and the sharp base "
                    f"(x = {self.length - stagnation_x:.6g} m), got {self.cut_length}"
                )
            theta_cut = float(contour.theta_at(x_cut))
            return theta_cut

        # cut given as the contour's slope angle: the slope falls from the tangency
        # point to 0 at the sharp base
        slope_tangency_deg = math.degrees(math.atan(float(contour.slope(theta_tangency))))
        if not 0.0 < self.cut_slope_deg < slope_tangency_deg:
            raise ValueError(
                f"cut_slope_deg must lie in (0, {slope_tangency_deg:.6g}) deg (the contour's "
                f"slope at the nose junction), got {self.cut_slope_deg}"
            )
        slope_cut = math.tan(math.radians(self.cut_slope_deg))
        theta_cut = _bisect(
            lambda theta: float(contour.slope(theta)) - slope_cut, theta_tangency, math.pi
        )

        return theta_cut

    def _contour_arc(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Contour arc length from the tangency point to theta (exact to round-off)."""

        # table panel holding each theta
        n_panels = self._table_theta.size - 1
        panel = np.searchsorted(self._table_theta, theta, side="right") - 1
        panel = np.clip(panel, 0, n_panels - 1)

        # table value at the panel start plus one Gauss-Legendre panel to theta
        panel_start = self._table_theta[panel]
        partial = _gauss_legendre(self._contour.speed, panel_start, theta)
        arc = self._table_arc[panel] + partial

        return arc

    def _contour_theta(self, arc: NDArray[np.float64]) -> NDArray[np.float64]:
        """theta at a contour arc length from the tangency point (Newton from the table)."""

        # start from the table's linear interpolation
        theta = np.interp(arc, self._table_arc, self._table_theta)

        # Newton: d(arc)/d(theta) is the speed
        for _ in range(_NEWTON_STEPS):
            residual = self._contour_arc(theta) - arc
            theta = theta - residual / self._contour.speed(theta)
            theta = np.clip(theta, self._theta_tangency, self._theta_cut)

        return theta

    def _locate(
        self, s_arr: NDArray[np.float64]
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
        """Nose mask, nose polar angle phi and contour theta for each s.

        phi is clipped to the nose and theta to the contour, so every s gets valid
        values for both pieces; the mask picks which one applies.
        """

        # nose: polar angle, clipped to the nose
        s_junction = self.junction_arc_length
        on_nose = s_arr <= s_junction
        phi = np.minimum(s_arr, s_junction) / self.nose_radius

        # contour: theta from the arc length past the junction
        arc_on_contour = np.maximum(s_arr - s_junction, 0.0)
        theta = self._contour_theta(arc_on_contour)

        return on_nose, phi, theta


# --------------------------------------------------
# helpers
# --------------------------------------------------
def _gauss_legendre(
    function: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    lower: ArrayLike,
    upper: ArrayLike,
) -> NDArray[np.float64]:
    """Integral of a smooth function from lower to upper, one Gauss-Legendre panel each.

    Args:
        function: Vectorized integrand.
        lower: Lower limit(s).
        upper: Upper limit(s), same shape as lower.

    Returns:
        Integral(s) with the shape of lower.
    """

    # map the nodes from [-1, 1] onto each panel
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    half_width = 0.5 * (upper - lower)
    middle = 0.5 * (upper + lower)
    nodes = middle[..., None] + half_width[..., None] * _GAUSS_NODES

    # weighted sum
    integral = half_width * np.sum(function(nodes) * _GAUSS_WEIGHTS, axis=-1)

    return integral


def _bisect(function: Callable[[float], float], lower: float, upper: float) -> float:
    """Root of a scalar function that changes sign on [lower, upper], to round-off.

    Args:
        function: Scalar function.
        lower: Lower end of the bracket.
        upper: Upper end of the bracket.

    Returns:
        The root.

    Raises:
        ValueError: If the function has the same sign at both ends.
    """

    # check the bracket
    f_lower = function(lower)
    f_upper = function(upper)
    if f_lower == 0.0:
        return lower
    if f_upper == 0.0:
        return upper
    if (f_lower > 0.0) == (f_upper > 0.0):
        raise ValueError(f"no sign change on [{lower}, {upper}]: f = {f_lower}, {f_upper}")

    # halve the bracket, keeping the sign change inside, until it can't shrink further
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (lower + upper)
        if middle <= lower or middle >= upper:
            break
        f_middle = function(middle)
        if f_middle == 0.0:
            return middle
        if (f_middle > 0.0) == (f_lower > 0.0):
            lower = middle
            f_lower = f_middle
        else:
            upper = middle
    root = 0.5 * (lower + upper)

    return root
