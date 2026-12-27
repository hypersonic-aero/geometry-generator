# Wavy walls

Any body can carry a wall perturbation: the wall moves along the body's normal by

    h(s) = E(s) * sum_k A_k cos(2 pi s / lambda_k + phi_k)

with s the body's arc length from the stagnation point and E(s) an envelope that is 0
outside the perturbed range and rises to 1 over a ramp at each end. The ramps are
quintic smoothsteps (10 t^3 - 15 t^4 + 6 t^5), so the wall has continuous slope and
curvature where the waves begin and end.

## In a geometry file

`geometry <type> init --wavy` writes the template with the table and
`points_per_wavelength`; plain `init` writes the smooth body only:

```bash
geometry cone init --wavy
```

```toml
[geometry.perturbation]
x_start = 0.1             # onset ramp begins, axial position [m]
x_end = 0.2               # offset ramp ends, axial position [m]
ramp_length = 0.01        # onset and offset, along the wall [m]

[[geometry.perturbation.modes]]
wavelength = 4.0e-3       # along the wall [m]
amplitude = 50.0e-6       # along the wall normal [m]
phase_deg = 0.0           # at the stagnation point [deg]

[points]
points_per_wavelength = 20
```

- **Positions are axial, lengths are along the wall.** `x_start` and `x_end` are what a
  drawing or a measurement of a model gives, and they stay put when the nose radius
  changes; `wavelength` and `ramp_length` are arc lengths of the smooth body.
- **The phase is the mode's phase at the stagnation point** (s = 0), not at `x_start`.
- **The table is part of `[geometry]`**, so the wavy wall comes with the body wherever
  the body is read: `geometry run`, `load_geometry`, or a `[geometry]` table written
  straight into another tool's config. `build()` gives the wavy wall, `build_body()`
  the smooth body.
- **The range must not contain a body junction** (e.g. the nose junction): the body's
  curvature jumps there, and the wavy wall would get a small kink.
- **Azimuthal modes** (`azimuthal_order`, 3D waves on a body of revolution) are in the
  model but refused in a geometry file: its outputs are 2D.

## Moldline output

`run` samples a wavy wall like any other profile, with equal steps on each piece.
`points_per_wavelength` (needed with a perturbation, refused without) sets the largest
step on the piece the waves lie on: shortest wavelength / points_per_wavelength. `run`
raises that piece's count (`n_body`, say) to the smallest that gives this step, and
says so; a count that already gives it is kept. The `[points]` counts are minimums.

The step holds along the whole piece, not only over the waves: 0.2 mm steps on a
0.5 m cone are about 2500 points, though the waves cover 0.1 m of it.

The moldline's `s` column is the smooth body's arc length (the wavy wall itself is a
little longer); x, y, the normals and the curvature are those of the wavy wall.

## In code

```python
from geometry_generator import BluntedWedge, FourierMode, PerturbedProfile, WallPerturbation

cone = BluntedWedge(nose_radius=1e-3, length=0.3, half_angle=7.0)
waves = WallPerturbation(
    modes=(FourierMode(amplitude=50e-6, wavelength=4e-3),),
    s_start=0.10,
    s_end=0.20,
    ramp_length=0.01,
)
wavy = PerturbedProfile(base=cone, perturbation=waves)
```

`PerturbedProfile` has the `Profile2D` methods (`point`, `tangent`, `normal`,
`curvature`), exact for the wavy curve, with the body's arc length as parameter.
`wavy.height(s)` gives h, and `wavy.metadata` what a mesher needs: the perturbed range
(ramps included), the shortest and longest wavelength, the bound on |h| and whether the
waves are axisymmetric. The geometry never chooses a point spacing.

## Bodies with varying curvature

The wavy wall's curvature depends on how the body's curvature kappa changes along s:

    P'  = (1 + kappa h) T + h' N
    P'' = (kappa' h + 2 kappa h') T + (h'' - kappa (1 + kappa h)) N

with T and N the body's unit tangent and normal. kappa' is 0 on arcs and straight lines
(plate, wedge, cone, tangent ogive) and varies on the von Karman contour. Every body
provides it as `curvature_derivative(s)` (the `BaseProfile2D` protocol); a wavy wall is a
`Profile2D` but not a `BaseProfile2D`, so it can't be perturbed again.
