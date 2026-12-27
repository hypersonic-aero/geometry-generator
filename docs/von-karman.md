# Von Karman body

A spherically blunted von Karman ogive (the Haack series with C = 0), cut with a flat
base. The profile is the meridian of the axisymmetric body; the flat base, from the cut
down to the axis, is not part of the wall.

```bash
geometry von-karman init       # write geometry.toml
geometry von-karman run        # write von-karman.csv next to it
```

## Definition

The sharp body has length `length` (L) and base radius `base_radius` (R). With X the
axial distance from its sharp tip and theta = arccos(1 - 2 X / L),

    r(X) = (R / sqrt(pi)) sqrt(theta - sin(2 theta) / 2)

so r = 0 at the tip and r = R with zero slope at X = L.

- **Nose:** a sphere of radius `nose_radius` (r_n < R), centred on the axis and tangent
  to the contour from inside. The stagnation point lies behind the sharp tip; the body's
  x is measured from it.
- **Cut:** the body ends at a plane, given either by `cut_length` (axial length from the
  stagnation point) or by `cut_slope_deg` (the contour's slope angle there), exactly one
  of the two. The cut must lie ahead of the sharp base: there the contour's curvature
  grows without bound (r - R behaves like (L - X)^(3/2)).

The arc length s runs from the stagnation point around the nose and along the contour
to the cut. Position and slope are continuous at the nose junction; the curvature jumps
there from 1 / r_n to the contour's value.

## From a model's dimensions

A model is often known by its base radius, its nose and where and how wide it is cut,
rather than by the length of the sharp body it was cut from. `from_cut_radius` solves
for that length:

```python
from geometry_generator import BluntedVonKarman

body = BluntedVonKarman.from_cut_radius(
    nose_radius=5e-3, base_radius=0.05, cut_length=0.2, cut_radius=0.045
)
print(body.length, body.cut_point)
```

## Keys

| Key | Meaning |
|---|---|
| `nose_radius` | Nose radius r_n [m], smaller than `base_radius` |
| `length` | Length L of the sharp body, tip to base [m] |
| `base_radius` | Base radius R of the sharp body [m] |
| `cut_length` | Cut at this axial length from the stagnation point [m] |
| `cut_slope_deg` | Or: cut where the contour's slope angle is this [deg] |

The body's curvature varies along the contour; `curvature_derivative(s)` gives its rate
d(kappa)/ds, which a [wall perturbation](perturbation.md) on this body needs.
