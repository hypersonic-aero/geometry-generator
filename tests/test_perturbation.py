"""Tests for the Fourier wall perturbation and the perturbed (wavy) profile."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from geometry_generator import (
    BluntedTangentOgive,
    BluntedVonKarman,
    BluntedWedge,
    FourierMode,
    PerturbedProfile,
    WallPerturbation,
    arc_length_at_x,
)

# --------------------------------------------------
# test cases: two modes, a long and a short one, with a phase and a negative amplitude
# --------------------------------------------------
MODES = (
    FourierMode(amplitude=50.0e-6, wavelength=2.0e-3, phase=0.3),
    FourierMode(amplitude=-20.0e-6, wavelength=0.7e-3),
)
RAMP_LENGTH = 3.0e-3
WAVY_LENGTH = 20.0e-3

# step for central finite differences along s
FD_STEP = 1.0e-7

# bodies with every kind of piece the waves can lie on: a straight line (plate, cone),
# a circular arc (ogive) and a contour of varying curvature (von Karman)
BODIES = {
    "plate": BluntedWedge(nose_radius=1.0e-3, length=0.1),
    "cone": BluntedWedge(nose_radius=1.0e-3, length=0.1, half_angle=7.0),
    "ogive": BluntedTangentOgive(nose_radius=1.0e-3, length=0.3, base_radius=0.05),
    "von-karman": BluntedVonKarman(
        nose_radius=1.0e-3, length=0.3, base_radius=0.05, cut_length=0.25
    ),
}


def waves_behind_the_nose(body, offset: float = 2.0e-3) -> PerturbedProfile:
    """The two modes over WAVY_LENGTH, starting a little behind the nose junction."""

    # range on the piece behind the nose
    s_start = body.junction_arc_length + offset
    perturbation = WallPerturbation(
        modes=MODES, s_start=s_start, s_end=s_start + WAVY_LENGTH, ramp_length=RAMP_LENGTH
    )
    wall = PerturbedProfile(base=body, perturbation=perturbation)
    return wall


def inside_the_waves(wall: PerturbedProfile, n_points: int = 401) -> np.ndarray:
    """Body arc lengths over the perturbed range, a few steps in from its ends."""
    margin = 10.0 * FD_STEP
    s = np.linspace(wall.perturbation.s_start + margin, wall.perturbation.s_end - margin, n_points)
    return s


@dataclass(frozen=True)
class BodyWithoutCurvatureRate:
    """A body that reports d(kappa)/ds = 0 everywhere: the constant-curvature assumption."""

    body: BluntedVonKarman

    @property
    def total_length(self) -> float:
        return self.body.total_length

    @property
    def junctions(self) -> np.ndarray:
        return self.body.junctions

    def point(self, s):
        return self.body.point(s)

    def tangent(self, s):
        return self.body.tangent(s)

    def normal(self, s):
        return self.body.normal(s)

    def curvature(self, s):
        return self.body.curvature(s)

    def curvature_derivative(self, s):
        return np.zeros_like(np.asarray(s, dtype=float))


def curvature_by_finite_differences(wall: PerturbedProfile, s: np.ndarray) -> np.ndarray:
    """Turning rate of the tangent per unit length of the wavy curve (clockwise positive)."""

    # length of the curve per unit body arc length, |dP/ds|
    x_plus, y_plus = wall.point(s + FD_STEP)
    x_minus, y_minus = wall.point(s - FD_STEP)
    speed = np.hypot(x_plus - x_minus, y_plus - y_minus) / (2.0 * FD_STEP)

    # tangent turning rate
    tx, ty = wall.tangent(s)
    tx_plus, ty_plus = wall.tangent(s + FD_STEP)
    tx_minus, ty_minus = wall.tangent(s - FD_STEP)
    turning = (tx * (ty_plus - ty_minus) - ty * (tx_plus - tx_minus)) / (2.0 * FD_STEP)

    # convex positive
    kappa = -turning / speed
    return kappa


# --------------------------------------------------
# the perturbation model
# --------------------------------------------------
@pytest.fixture
def perturbation() -> WallPerturbation:
    """The two modes over [2, 12] mm with 3 mm ramps."""
    return WallPerturbation(modes=MODES, s_start=2.0e-3, s_end=12.0e-3, ramp_length=RAMP_LENGTH)


def test_height_derivatives_match_finite_differences(perturbation: WallPerturbation) -> None:
    """h' and h'' are the derivatives of h (central differences)."""

    # evaluate around every s
    s = np.linspace(0.0, 14.0e-3, 2001)
    step = 1.0e-8
    h, dh, ddh, _ = perturbation.height(s)
    h_plus, dh_plus, _, _ = perturbation.height(s + step)
    h_minus, dh_minus, _, _ = perturbation.height(s - step)

    # check
    np.testing.assert_allclose(dh, (h_plus - h_minus) / (2.0 * step), atol=1e-7)
    np.testing.assert_allclose(
        ddh, (dh_plus - dh_minus) / (2.0 * step), atol=1e-3 * np.abs(ddh).max()
    )


def test_height_is_zero_outside_and_c2_at_the_ramp_ends(perturbation: WallPerturbation) -> None:
    """h, h' and h'' are 0 outside the range and tend to 0 at its ends; E = 1 in between."""

    # outside and at the ends: exactly 0
    outside = np.array([0.0, 1.9e-3, 2.0e-3, 12.0e-3, 13.0e-3])
    h, dh, ddh, _ = perturbation.height(outside)
    assert np.all(h == 0.0) and np.all(dh == 0.0) and np.all(ddh == 0.0)

    # just inside the ends: all three still near 0 (continuity of h, h', h'')
    tiny = 1.0e-9
    near = np.array([2.0e-3 + tiny, 12.0e-3 - tiny])
    h, dh, ddh, _ = perturbation.height(near)
    assert np.all(np.abs(h) < 1e-15) and np.all(np.abs(dh) < 1e-9) and np.all(np.abs(ddh) < 1e-2)

    # between the ramps the envelope is 1
    value, first, second = perturbation.envelope(np.linspace(5.0e-3, 9.0e-3, 11))
    np.testing.assert_array_equal(value, 1.0)
    np.testing.assert_array_equal(first, 0.0)
    np.testing.assert_array_equal(second, 0.0)


def test_azimuthal_modes_vary_with_theta() -> None:
    """A mode of order m shifts its phase by m theta; dh/dtheta is its derivative."""

    # a single m = 4 mode
    mode = FourierMode(amplitude=1.0e-5, wavelength=1.0e-3, azimuthal_order=4)
    perturbation = WallPerturbation(modes=(mode,), s_start=0.0, s_end=1.0e-2, ramp_length=0.0)

    # a quarter turn of 4 theta flips the sign
    h_0, _, _, dh_dtheta = perturbation.height(5.0e-3, 0.0)
    h_1, _, _, _ = perturbation.height(5.0e-3, math.pi / 4.0)
    assert float(h_1) == pytest.approx(-float(h_0))

    # dh/dtheta against a central difference
    step = 1.0e-7
    h_plus, _, _, _ = perturbation.height(5.0e-3, step)
    h_minus, _, _, _ = perturbation.height(5.0e-3, -step)
    assert float(dh_dtheta) == pytest.approx(
        float((h_plus - h_minus) / (2.0 * step)), rel=1e-6, abs=1e-12
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s_start": 2.0e-3, "s_end": 1.0e-3, "ramp_length": 0.0},
        {"s_start": -1.0e-3, "s_end": 1.0e-3, "ramp_length": 0.0},
        {"s_start": 0.0, "s_end": 1.0e-3, "ramp_length": 0.6e-3},
        {"s_start": 0.0, "s_end": 1.0e-3, "ramp_length": -0.1e-3},
    ],
)
def test_bad_ranges_are_refused(kwargs: dict) -> None:
    """s_start < s_end from 0 on, and both ramps must fit in the range."""
    with pytest.raises(ValueError):
        WallPerturbation(modes=MODES, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"amplitude": float("nan"), "wavelength": 1.0e-3},
        {"amplitude": 1.0e-6, "wavelength": 0.0},
    ],
)
def test_bad_modes_are_refused(kwargs: dict) -> None:
    """A mode needs a finite amplitude and a positive wavelength."""
    with pytest.raises(ValueError):
        FourierMode(**kwargs)


# --------------------------------------------------
# the wavy wall against its body
# --------------------------------------------------
@pytest.mark.parametrize("name", list(BODIES))
def test_zero_amplitude_gives_the_body_exactly(name: str) -> None:
    """With amplitude 0 every method returns the body's values, bit for bit."""

    # a mode of amplitude 0 behind the nose
    body = BODIES[name]
    flat = WallPerturbation(
        modes=(FourierMode(amplitude=0.0, wavelength=1.0e-3),),
        s_start=body.junction_arc_length,
        s_end=body.junction_arc_length + WAVY_LENGTH,
        ramp_length=RAMP_LENGTH,
    )
    wall = PerturbedProfile(base=body, perturbation=flat)

    # check over the whole profile
    s = np.linspace(0.0, body.total_length, 501)
    for method in ("point", "tangent", "normal"):
        for wall_values, body_values in zip(
            getattr(wall, method)(s), getattr(body, method)(s), strict=True
        ):
            np.testing.assert_array_equal(wall_values, body_values)
    np.testing.assert_array_equal(wall.curvature(s), body.curvature(s))


@pytest.mark.parametrize("name", list(BODIES))
def test_wall_moves_by_h_along_the_body_normal(name: str) -> None:
    """P - X has the length h along the body normal and none along the tangent."""

    # the wavy wall and its body at the same s
    wall = waves_behind_the_nose(BODIES[name])
    body = wall.base
    s = np.linspace(0.0, body.total_length, 4001)
    x, y = wall.point(s)
    x_body, y_body = body.point(s)
    nx, ny = body.normal(s)
    tx, ty = body.tangent(s)

    # check: to round-off of the coordinates
    along_normal = (x - x_body) * nx + (y - y_body) * ny
    along_tangent = (x - x_body) * tx + (y - y_body) * ty
    scale = np.finfo(float).eps * np.abs(np.concatenate([x, y])).max()
    np.testing.assert_allclose(along_normal, wall.height(s), rtol=0.0, atol=4.0 * scale)
    np.testing.assert_allclose(along_tangent, 0.0, rtol=0.0, atol=4.0 * scale)


@pytest.mark.parametrize("name", list(BODIES))
def test_tangent_normal_and_curvature_match_the_curve(name: str) -> None:
    """Tangent, normal and curvature agree with finite differences of the wavy points."""

    # the wavy wall over its waves
    wall = waves_behind_the_nose(BODIES[name])
    s = inside_the_waves(wall)

    # tangent: the normalized central difference of the points
    x_plus, y_plus = wall.point(s + FD_STEP)
    x_minus, y_minus = wall.point(s - FD_STEP)
    dx = (x_plus - x_minus) / (2.0 * FD_STEP)
    dy = (y_plus - y_minus) / (2.0 * FD_STEP)
    speed = np.hypot(dx, dy)
    tx, ty = wall.tangent(s)
    np.testing.assert_allclose(tx, dx / speed, atol=1e-7)
    np.testing.assert_allclose(ty, dy / speed, atol=1e-7)

    # normal: unit, perpendicular to the curve, into the flow (left of the tangent)
    nx, ny = wall.normal(s)
    np.testing.assert_allclose(np.hypot(nx, ny), 1.0, rtol=1e-14)
    assert np.abs(nx * dx + ny * dy).max() / speed.min() < 1e-7
    np.testing.assert_allclose(tx * ny - ty * nx, 1.0, rtol=1e-14)

    # curvature: the turning rate of the tangent per unit length of the curve
    kappa = wall.curvature(s)
    kappa_fd = curvature_by_finite_differences(wall, s)
    np.testing.assert_allclose(kappa, kappa_fd, rtol=0.0, atol=1e-5 * np.abs(kappa).max())


def test_the_body_curvature_rate_matters_on_the_von_karman_contour() -> None:
    """Without the kappa' h term the wavy curvature misses on a contour of varying curvature."""

    # the same waves just behind the junction, where the contour's curvature changes fastest
    body = BODIES["von-karman"]
    wall = waves_behind_the_nose(body, offset=0.0)
    assumed_constant = PerturbedProfile(
        base=BodyWithoutCurvatureRate(body), perturbation=wall.perturbation
    )
    s = inside_the_waves(wall)
    kappa_fd = curvature_by_finite_differences(wall, s)
    tolerance = 1e-6 * np.abs(kappa_fd).max()

    # check: the full formula agrees, the constant-curvature one doesn't
    assert np.abs(wall.curvature(s) - kappa_fd).max() < tolerance
    assert np.abs(assumed_constant.curvature(s) - kappa_fd).max() > 10.0 * tolerance


@pytest.mark.parametrize("name", list(BODIES))
def test_c2_at_the_onset_and_offset(name: str) -> None:
    """The wavy wall joins its body at both ramp ends in position, slope and curvature.

    Outside the range the wall is the body, exactly. Inside, a distance delta from an
    end, the differences vanish like delta^3 (position, h), delta^2 (slope, h') and
    delta (curvature, h''): ten times closer gives 1000, 100 and 10 times less.
    """

    # the wavy wall and its body; each end with the direction into the range
    wall = waves_behind_the_nose(BODIES[name])
    body = wall.base
    ends = [(wall.perturbation.s_start, 1.0), (wall.perturbation.s_end, -1.0)]

    for s_end, inward in ends:
        # outside, up to the end itself: the body exactly
        s_out = np.array([s_end - inward * 1.0e-6, s_end])
        for wall_values, body_values in zip(wall.point(s_out), body.point(s_out), strict=True):
            np.testing.assert_array_equal(wall_values, body_values)
        for wall_values, body_values in zip(wall.tangent(s_out), body.tangent(s_out), strict=True):
            np.testing.assert_array_equal(wall_values, body_values)
        np.testing.assert_array_equal(wall.curvature(s_out), body.curvature(s_out))

        # inside: the differences at delta and at delta / 10
        differences = []
        for delta in (1.0e-5, 1.0e-6):
            s_in = s_end + inward * delta
            position = abs(float(wall.height(s_in)))
            tx, ty = wall.tangent(s_in)
            tx_body, ty_body = body.tangent(s_in)
            slope = abs(float(tx * ty_body - ty * tx_body))
            curvature = abs(float(wall.curvature(s_in) - body.curvature(s_in)))
            differences.append([position, slope, curvature])
        ratios = np.array(differences[0]) / np.array(differences[1])

        # check: the rates of a C2 join
        assert 500.0 < ratios[0] < 2000.0, ratios
        assert 50.0 < ratios[1] < 200.0, ratios
        assert 5.0 < ratios[2] < 20.0, ratios


def test_metadata_gives_the_range_and_the_scales() -> None:
    """The metadata holds the perturbed range (ramps included) and the wave scales."""

    # wavy cone
    wall = waves_behind_the_nose(BODIES["cone"])
    metadata = wall.metadata

    # check
    assert metadata.s_start == wall.perturbation.s_start
    assert metadata.s_end == wall.perturbation.s_end
    assert metadata.s_end - metadata.s_start == pytest.approx(WAVY_LENGTH)
    assert metadata.ramp_length == RAMP_LENGTH
    assert metadata.shortest_wavelength == 0.7e-3
    assert metadata.longest_wavelength == 2.0e-3
    assert metadata.max_amplitude == pytest.approx(70.0e-6)
    assert metadata.axisymmetric is True

    # h stays within the bound and is 0 outside the range
    s = np.linspace(0.0, wall.total_length, 20001)
    h = wall.height(s)
    assert np.abs(h).max() <= metadata.max_amplitude
    outside = (s <= metadata.s_start) | (s >= metadata.s_end)
    np.testing.assert_array_equal(h[outside], 0.0)


def test_wavy_plate_is_y_equals_h_on_the_flat_part() -> None:
    """On the flat part of a plate the wall is y = r_n + h at unchanged x."""

    # waves on the flat part
    plate = BODIES["plate"]
    wall = waves_behind_the_nose(plate)
    s = np.linspace(plate.junction_arc_length + 1.0e-6, plate.total_length, 2001)

    # check: x as on the plate, y = r_n + h(s), s = s_j + (x - r_n)
    x, y = wall.point(s)
    x_plate, _ = plate.point(s)
    np.testing.assert_array_equal(x, x_plate)
    np.testing.assert_allclose(y - plate.nose_radius, wall.height(s), rtol=0.0, atol=1e-18)
    np.testing.assert_allclose(
        s, plate.junction_arc_length + (x - plate.nose_radius), rtol=0.0, atol=1e-16
    )


def test_wavy_cone_matches_a_closed_form_reference() -> None:
    """On a straight cone the wavy wall is the line point plus h along the fixed normal.

    The reference below writes the envelope and the series out by hand, independently
    of WallPerturbation, and the line from the junction at the half-angle.
    """

    # a 10 deg cone with two modes, one with a phase, over [x = 0.08 to 0.14 m]
    cone = BluntedWedge(nose_radius=1.0e-3, length=0.2, half_angle=10.0)
    s_start, s_end = arc_length_at_x(cone, [0.08, 0.14])
    ramp = 5.0e-3
    modes = (
        FourierMode(amplitude=40.0e-6, wavelength=3.0e-3),
        FourierMode(amplitude=20.0e-6, wavelength=1.5e-3, phase=math.radians(60.0)),
    )
    wall = PerturbedProfile(
        base=cone,
        perturbation=WallPerturbation(
            modes=modes, s_start=float(s_start), s_end=float(s_end), ramp_length=ramp
        ),
    )

    # reference envelope: quintic smoothstep up and down, 1 in between
    s = np.linspace(cone.junction_arc_length, cone.total_length, 5001)
    t_up = np.clip((s - s_start) / ramp, 0.0, 1.0)
    t_down = np.clip((s_end - s) / ramp, 0.0, 1.0)
    envelope = (10 * t_up**3 - 15 * t_up**4 + 6 * t_up**5) * (
        10 * t_down**3 - 15 * t_down**4 + 6 * t_down**5
    )

    # reference series and wall
    series = 40.0e-6 * np.cos(2 * np.pi * s / 3.0e-3) + 20.0e-6 * np.cos(
        2 * np.pi * s / 1.5e-3 + np.pi / 3.0
    )
    h = envelope * series
    theta = math.radians(10.0)
    x_j, y_j = cone.junction_point
    x_ref = x_j + (s - cone.junction_arc_length) * math.cos(theta) - h * math.sin(theta)
    y_ref = y_j + (s - cone.junction_arc_length) * math.sin(theta) + h * math.cos(theta)

    # check: to round-off
    x, y = wall.point(s)
    np.testing.assert_allclose(x, x_ref, rtol=0.0, atol=1e-16)
    np.testing.assert_allclose(y, y_ref, rtol=0.0, atol=1e-16)
    assert np.abs(h).max() > 50.0e-6


# --------------------------------------------------
# validation of the wavy wall
# --------------------------------------------------
def test_perturbation_must_lie_on_the_body() -> None:
    """A range past the end of the body is refused."""
    body = BluntedWedge(nose_radius=1.0e-3, length=0.01)
    with pytest.raises(ValueError, match="past the end"):
        PerturbedProfile(
            base=body,
            perturbation=WallPerturbation(modes=MODES, s_start=0.0, s_end=1.0, ramp_length=0.0),
        )


def test_a_junction_inside_the_range_is_refused() -> None:
    """Waves across the nose junction would kink the wall there; ending at it is fine."""

    # across the junction: refused
    cone = BODIES["cone"]
    s_junction = cone.junction_arc_length
    across = WallPerturbation(
        modes=MODES, s_start=0.5 * s_junction, s_end=s_junction + 5.0e-3, ramp_length=1.0e-4
    )
    with pytest.raises(ValueError, match="contains the body junction"):
        PerturbedProfile(base=cone, perturbation=across)

    # starting at the junction: accepted
    from_junction = WallPerturbation(
        modes=MODES, s_start=s_junction, s_end=s_junction + 5.0e-3, ramp_length=1.0e-3
    )
    PerturbedProfile(base=cone, perturbation=from_junction)


def test_a_wavy_wall_cannot_be_perturbed_again() -> None:
    """The base must provide curvature_derivative; a PerturbedProfile doesn't."""
    wall = waves_behind_the_nose(BODIES["cone"])
    with pytest.raises(TypeError, match="can't be perturbed again"):
        PerturbedProfile(base=wall, perturbation=wall.perturbation)


# --------------------------------------------------
# axial positions to arc length
# --------------------------------------------------
@pytest.mark.parametrize("name", list(BODIES))
def test_arc_length_at_x_inverts_x(name: str) -> None:
    """arc_length_at_x gives the s whose point has the given x, to round-off."""

    # positions over the whole body, nose included
    body = BODIES[name]
    x_end, _ = body.point(body.total_length)
    x = np.linspace(0.0, float(x_end), 41)

    # check
    s = arc_length_at_x(body, x)
    x_back, _ = body.point(s)
    np.testing.assert_allclose(x_back, x, rtol=0.0, atol=1e-15)
    assert s[0] == 0.0 and s[-1] == body.total_length


def test_arc_length_at_x_refuses_positions_off_the_body() -> None:
    """x past the end of the body is refused."""
    with pytest.raises(ValueError, match="axial extent"):
        arc_length_at_x(BODIES["cone"], 0.2)
