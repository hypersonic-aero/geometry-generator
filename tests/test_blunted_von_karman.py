"""Tests for the spherically blunted von Karman ogive cut with a flat base."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math

import numpy as np
import pytest

from geometry_generator import BluntedVonKarman

# --------------------------------------------------
# test cases: a fineness-3 von Karman ogive with a nose of a tenth of its base radius
# --------------------------------------------------
BASE_RADIUS = 0.05
LENGTH = 0.3
NOSE_RADIUS = 0.1 * BASE_RADIUS
CUT_LENGTH = 0.2

# small step either side of the junction for continuity checks
JUNCTION_STEP = 1.0e-12

# step for central finite differences along s
FD_STEP = 1.0e-6


@pytest.fixture(scope="module")
def body() -> BluntedVonKarman:
    """The body, cut 0.2 m behind the stagnation point."""
    return BluntedVonKarman(
        nose_radius=NOSE_RADIUS, length=LENGTH, base_radius=BASE_RADIUS, cut_length=CUT_LENGTH
    )


def haack_radius(x_sharp: np.ndarray) -> np.ndarray:
    """The von Karman contour r(X), X from the sharp tip, independently of the class."""

    # theta = arccos(1 - 2 X / L), r = (R / sqrt(pi)) sqrt(theta - sin(2 theta) / 2)
    theta = np.arccos(1.0 - 2.0 * x_sharp / LENGTH)
    radius = BASE_RADIUS / np.sqrt(np.pi) * np.sqrt(theta - np.sin(2.0 * theta) / 2.0)
    return radius


def contour_s(body: BluntedVonKarman, n_points: int, margin: float = 1.0e-4) -> np.ndarray:
    """Arc lengths inside the contour, a margin away from the junction and the cut."""
    return np.linspace(body.junction_arc_length + margin, body.total_length - margin, n_points)


# --------------------------------------------------
# the contour and the cut
# --------------------------------------------------
def test_contour_is_the_haack_formula(body: BluntedVonKarman) -> None:
    """Points past the junction lie on r(X) of the von Karman formula, in sharp coordinates."""

    # sample the contour
    s = np.linspace(body.junction_arc_length, body.total_length, 501)
    x, y = body.point(s)

    # check
    x_sharp = x - body.sharp_tip_x
    np.testing.assert_allclose(y, haack_radius(x_sharp), rtol=1e-12, atol=1e-15)


def test_the_wall_ends_at_the_cut(body: BluntedVonKarman) -> None:
    """The last point is the cut point, cut_length behind the stagnation point."""

    # evaluate at the end
    x_end, y_end = body.point(body.total_length)

    # check
    x_cut, r_cut = body.cut_point
    assert x_cut == pytest.approx(CUT_LENGTH, rel=1e-14)
    assert float(x_end) == pytest.approx(x_cut, rel=1e-12)
    assert float(y_end) == pytest.approx(r_cut, rel=1e-12)
    assert r_cut == pytest.approx(float(haack_radius(np.array(x_cut - body.sharp_tip_x))))


def test_cut_slope_from_finite_differences(body: BluntedVonKarman) -> None:
    """The reported slope angle at the cut is the contour's dr/dX there."""

    # central difference of the formula at the cut
    x_cut_sharp = body.cut_point[0] - body.sharp_tip_x
    step = 1.0e-7
    slope = (
        haack_radius(np.array(x_cut_sharp + step)) - haack_radius(np.array(x_cut_sharp - step))
    ) / (2.0 * step)

    # check
    assert math.degrees(body.cut_angle) == pytest.approx(math.degrees(math.atan(slope)), abs=1e-6)


def test_cut_given_by_slope_is_the_same_body(body: BluntedVonKarman) -> None:
    """The other way to give the cut, the contour's slope there, gives the same body."""

    # build from the slope at the cut
    other = BluntedVonKarman(
        nose_radius=NOSE_RADIUS,
        length=LENGTH,
        base_radius=BASE_RADIUS,
        cut_slope_deg=math.degrees(body.cut_angle),
    )

    # check
    assert other.cut_point == pytest.approx(body.cut_point, rel=1e-9)
    assert other.total_length == pytest.approx(body.total_length, rel=1e-9)


def test_from_cut_radius_recovers_the_sharp_length(body: BluntedVonKarman) -> None:
    """Given where the body is cut and its radius there, the sharp length L comes back."""

    # solve for L from the body's own cut
    _, r_cut = body.cut_point
    solved = BluntedVonKarman.from_cut_radius(
        nose_radius=NOSE_RADIUS, base_radius=BASE_RADIUS, cut_length=CUT_LENGTH, cut_radius=r_cut
    )

    # check
    assert solved.length == pytest.approx(LENGTH, rel=1e-12)
    assert solved.cut_point == pytest.approx(body.cut_point, rel=1e-12)


# --------------------------------------------------
# blunting: tangency
# --------------------------------------------------
def test_junction_continuous_in_position_and_slope(body: BluntedVonKarman) -> None:
    """Position and slope are continuous at the nose/contour junction, with the contour's slope."""

    # evaluate just either side of the junction
    s_junction = body.junction_arc_length
    s = np.array([s_junction - JUNCTION_STEP, s_junction + JUNCTION_STEP])
    x, y = body.point(s)
    tx, ty = body.tangent(s)

    # check: no gap, same direction
    distance = math.hypot(x[1] - x[0], y[1] - y[0])
    assert abs(distance - 2.0 * JUNCTION_STEP) < 1e-15
    assert abs(tx[1] - tx[0]) < 1e-8
    assert abs(ty[1] - ty[0]) < 1e-8

    # check: the slope there is the formula's dr/dX (independent finite difference)
    x_junction, y_junction = body.junction_point
    x_sharp = x_junction - body.sharp_tip_x
    step = 1.0e-8
    slope = (haack_radius(np.array(x_sharp + step)) - haack_radius(np.array(x_sharp - step))) / (
        2.0 * step
    )
    assert float(ty[1] / tx[1]) == pytest.approx(slope, rel=1e-6)
    assert math.tan(body.tangency_angle) == pytest.approx(slope, rel=1e-6)
    assert (float(x[1]), float(y[1])) == pytest.approx((x_junction, y_junction), rel=1e-12)


def test_nose_sphere_touches_the_contour_once(body: BluntedVonKarman) -> None:
    """The nose sphere is r_n from the contour at the tangency point and farther elsewhere."""

    # distance from the sphere centre (r_n, 0) to a dense sample of the sharp contour
    x_sharp = np.linspace(1.0e-7, body.cut_point[0] - body.sharp_tip_x, 400001)
    distance = np.hypot(x_sharp + body.sharp_tip_x - NOSE_RADIUS, haack_radius(x_sharp))

    # check: the closest point is the junction, at distance r_n
    closest = int(np.argmin(distance))
    assert distance[closest] == pytest.approx(NOSE_RADIUS, rel=1e-8)
    x_junction, _ = body.junction_point
    spacing = x_sharp[1] - x_sharp[0]
    assert x_sharp[closest] + body.sharp_tip_x == pytest.approx(x_junction, abs=2.0 * spacing)

    # check: the stagnation point is the sphere's front, on the axis
    x0, y0 = body.point(0.0)
    assert (float(x0), float(y0)) == (0.0, 0.0)


# --------------------------------------------------
# parametrization and derivatives
# --------------------------------------------------
def test_arc_length_parametrization(body: BluntedVonKarman) -> None:
    """The polyline through dense samples has the profile's length; tangent = dP/ds."""

    # dense polyline
    s = np.linspace(0.0, body.total_length, 200001)
    x, y = body.point(s)
    polyline = np.hypot(np.diff(x), np.diff(y)).sum()
    assert polyline == pytest.approx(body.total_length, rel=1e-9)

    # tangent against central differences of the points
    s_mid = np.linspace(FD_STEP, body.total_length - FD_STEP, 997)
    x_plus, y_plus = body.point(s_mid + FD_STEP)
    x_minus, y_minus = body.point(s_mid - FD_STEP)
    tx, ty = body.tangent(s_mid)
    np.testing.assert_allclose((x_plus - x_minus) / (2.0 * FD_STEP), tx, atol=1e-6)
    np.testing.assert_allclose((y_plus - y_minus) / (2.0 * FD_STEP), ty, atol=1e-6)


def test_normals_are_unit_perpendicular_and_outward(body: BluntedVonKarman) -> None:
    """Normals have unit length, are perpendicular to the tangent, and point into the flow."""

    # sample the whole profile
    s = np.linspace(0.0, body.total_length, 401)
    tx, ty = body.tangent(s)
    nx, ny = body.normal(s)

    # check
    np.testing.assert_allclose(np.hypot(nx, ny), 1.0, rtol=1e-14)
    np.testing.assert_allclose(tx * nx + ty * ny, 0.0, atol=1e-15)
    assert np.all(ny[1:] > 0.0)


def test_curvature_against_the_turning_of_the_tangent(body: BluntedVonKarman) -> None:
    """Curvature is the rate the tangent turns (clockwise positive), convex on the contour."""

    # tangent angle by central differences
    s = contour_s(body, 301)
    tx_plus, ty_plus = body.tangent(s + FD_STEP)
    tx_minus, ty_minus = body.tangent(s - FD_STEP)
    turning = np.arctan2(ty_plus, tx_plus) - np.arctan2(ty_minus, tx_minus)
    kappa_fd = -turning / (2.0 * FD_STEP)

    # check
    kappa = body.curvature(s)
    np.testing.assert_allclose(kappa, kappa_fd, rtol=1e-5)
    assert np.all(kappa > 0.0)
    assert float(body.curvature(0.5 * body.junction_arc_length)) == pytest.approx(1.0 / NOSE_RADIUS)


def test_curvature_derivative_against_finite_differences(body: BluntedVonKarman) -> None:
    """d(kappa)/ds is the derivative of the curvature along s; 0 on the nose."""

    # central differences of the curvature on the contour
    s = contour_s(body, 301)
    kappa_plus = body.curvature(s + FD_STEP)
    kappa_minus = body.curvature(s - FD_STEP)
    rate_fd = (kappa_plus - kappa_minus) / (2.0 * FD_STEP)

    # check: the contour's curvature varies, and its rate matches
    rate = body.curvature_derivative(s)
    assert np.abs(rate).max() > 0.0
    np.testing.assert_allclose(rate, rate_fd, rtol=0.0, atol=1e-5 * np.abs(rate).max())

    # check: 0 on the nose
    s_nose = np.linspace(0.0, body.junction_arc_length, 11)
    np.testing.assert_array_equal(body.curvature_derivative(s_nose), 0.0)


def test_methods_keep_the_shape_of_s(body: BluntedVonKarman) -> None:
    """Array input in, same-shape arrays out."""

    # 2 x 3 arc lengths over both pieces
    s = np.linspace(0.0, body.total_length, 6).reshape(2, 3)

    # check
    x, y = body.point(s)
    nx, _ = body.normal(s)
    assert x.shape == y.shape == nx.shape == (2, 3)
    assert body.curvature(s).shape == body.curvature_derivative(s).shape == (2, 3)


def test_junctions_and_total_length(body: BluntedVonKarman) -> None:
    """One interior junction (the wall ends at the cut); s_j = r_n phi_j."""

    # check
    np.testing.assert_array_equal(body.junctions, [body.junction_arc_length])
    assert body.junction_arc_length == pytest.approx(NOSE_RADIUS * body.junction_angle)
    assert body.junction_angle == pytest.approx(0.5 * math.pi - body.tangency_angle)
    assert body.total_length > CUT_LENGTH


# --------------------------------------------------
# validation
# --------------------------------------------------
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"nose_radius": 0.0}, "nose_radius must be positive"),
        ({"base_radius": -0.05}, "base_radius must be positive"),
        ({"length": 0.0}, "length must be positive"),
        ({"nose_radius": 0.06}, "smaller than base_radius"),
        ({"cut_length": None}, "exactly one of cut_length and cut_slope_deg"),
        ({"cut_slope_deg": 5.0}, "exactly one of cut_length and cut_slope_deg"),
        ({"cut_length": 0.4}, "cut_length must put the cut"),
        ({"cut_length": 1.0e-4}, "cut_length must put the cut"),
    ],
)
def test_invalid_inputs_rejected(kwargs: dict, message: str) -> None:
    """Each validation rule raises with a message naming the problem."""

    # defaults, with one value broken
    arguments = {
        "nose_radius": NOSE_RADIUS,
        "length": LENGTH,
        "base_radius": BASE_RADIUS,
        "cut_length": CUT_LENGTH,
    }
    arguments.update(kwargs)

    with pytest.raises(ValueError, match=message):
        BluntedVonKarman(**arguments)


@pytest.mark.parametrize("cut_slope_deg", [0.0, 60.0])
def test_cut_slope_outside_the_contour_rejected(cut_slope_deg: float) -> None:
    """A cut slope of 0 (the sharp base) or steeper than the junction's is refused."""
    with pytest.raises(ValueError, match="cut_slope_deg must lie in"):
        BluntedVonKarman(
            nose_radius=NOSE_RADIUS,
            length=LENGTH,
            base_radius=BASE_RADIUS,
            cut_slope_deg=cut_slope_deg,
        )


def test_arc_length_outside_range_rejected(body: BluntedVonKarman) -> None:
    """Arc lengths past the end are rejected."""
    with pytest.raises(ValueError, match="arc length must lie"):
        body.point(body.total_length * 1.001)


# --------------------------------------------------
# sharp body behind the nose
# --------------------------------------------------
def test_sharp_profile_is_the_sharp_ogive_the_body_follows(body: BluntedVonKarman) -> None:
    """The sharp contour starts on the axis at sharp_tip_x, coincides with the body behind
    the junction, and continues as the cylinder of the base radius past the sharp base."""

    # build, past the sharp base
    x_sharp_base = body.sharp_tip_x + LENGTH
    x, y = body.sharp_profile(x_sharp_base + 0.05, 20001)

    # check: the tip on the axis
    assert (x[0], y[0]) == (pytest.approx(body.sharp_tip_x), 0.0)

    # check: behind the junction the two profiles are the same
    s_contour = np.linspace(body.junction_arc_length, body.total_length, 50)
    x_body, y_body = body.point(s_contour)
    np.testing.assert_allclose(np.interp(x_body, x, y), y_body, rtol=0.0, atol=1e-7)

    # check: the cylinder of the base radius past the sharp base
    np.testing.assert_allclose(y[x >= x_sharp_base], BASE_RADIUS, rtol=1e-12)


def test_sharp_profile_rejects_an_end_ahead_of_the_tip(body: BluntedVonKarman) -> None:
    """x_end must lie past the sharp tip."""
    with pytest.raises(ValueError, match="past the sharp tip"):
        body.sharp_profile(body.sharp_tip_x - 0.01, 11)
