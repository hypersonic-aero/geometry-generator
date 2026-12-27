# geometry-generator

Exact 2D profiles of canonical high-speed test geometries, and a CLI that writes their moldlines.
Any of them can carry a smooth Fourier wall perturbation (a wavy wall).

[![Test](https://github.com/hypersonic-aero/geometry-generator/actions/workflows/test.yml/badge.svg)](https://github.com/hypersonic-aero/geometry-generator/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/hypersonic-aero/geometry-generator/branch/main/graph/badge.svg)](https://codecov.io/gh/hypersonic-aero/geometry-generator)
[![PyPI](https://img.shields.io/pypi/v/geometry-generator)](https://pypi.org/project/geometry-generator/)
[![Docs](https://img.shields.io/badge/docs-zensical-blue)](https://hypersonic-aero.github.io/geometry-generator/)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-≥3.11-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## Install

```bash
pip install geometry-generator
```

To upgrade an existing installation:

```bash
pip install --upgrade geometry-generator
```

## Quick Start

**API:**

```python
from geometry_generator import BluntedWedge, sample_moldline, write_moldline

# 7 deg sphere-cone meridian; half_angle = 0 (the default) is the blunted flat plate
cone = BluntedWedge(nose_radius=100e-6, length=0.5, half_angle=7.0)

# exact surface quantities at any arc length s from the stagnation point
x, y = cone.point(1.0e-3)
nx, ny = cone.normal(1.0e-3)        # unit normal, pointing into the flow
print(cone.junction_point)          # nose-body tangency point

# sample (84 nose + 200 body points, junction included) and write;
# the extension picks the format: .csv or .dat (Tecplot ASCII)
moldline = sample_moldline(cone, [84, 200])
write_moldline(moldline, "cone.dat")
```

A wavy wall: the body moved along its normal by a Fourier series with smooth ramps.
Its parameter s stays the smooth body's arc length.

```python
from geometry_generator import FourierMode, PerturbedProfile, WallPerturbation, arc_length_at_x

# waves of 4 mm and 50 um from x = 0.1 to 0.2 m, 10 mm ramps at both ends
s_start, s_end = arc_length_at_x(cone, [0.1, 0.2])
waves = WallPerturbation(
    modes=(FourierMode(amplitude=50e-6, wavelength=4e-3),),
    s_start=float(s_start),
    s_end=float(s_end),
    ramp_length=0.01,
)
wavy = PerturbedProfile(base=cone, perturbation=waves)
x, y = wavy.point(0.15)             # exact points, tangents, normals, curvature
print(wavy.metadata)                # perturbed range and wave scales, for meshing
```

**CLI:**

```bash
geometry plate init            # write geometry.toml (blunted flat plate)
geometry wedge init            # write geometry.toml (planar blunted wedge)
geometry cone init             # write geometry.toml (sphere-cone)
geometry tangent-ogive init    # write geometry.toml (blunted tangent ogive)
geometry von-karman init       # write geometry.toml (blunted von Karman ogive, cut)
geometry cone init --wavy      # the same, with a wavy wall ([geometry.perturbation])

geometry cone run              # write the moldline next to geometry.toml
```

Every geometry type writes `geometry.toml`. flow-theory and grid-generator read the
body from it (`geometry = "geometry.toml"` in their configs), so a case defines its
body once. With `--wavy`, `init` adds a `[geometry.perturbation]` table: the wall is
then wavy wherever the body is read.

## Documentation

Full documentation: https://hypersonic-aero.github.io/geometry-generator

## Testing

Run the ruff check and pytest in the project root:

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

## Code Style

This project follows established Python community conventions so that
contributors can focus on the physics rather than inventing formatting rules.

| Convention | What it covers | Reference |
|---|---|---|
| [PEP 8](https://peps.python.org/pep-0008/) | Code formatting, naming, whitespace | Python standard style guide |
| [PEP 257](https://peps.python.org/pep-0257/) | Docstring structure (triple-quoted, imperative mood) | Python standard docstring conventions |
| [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) | Docstring sections (`Args`, `Returns`, `Raises`) | Google Python style guide |
| [Ruff](https://docs.astral.sh/ruff/) | Automated linting and formatting | Enforces PEP 8 compliance automatically |
| [typing / TYPE_CHECKING](https://docs.python.org/3/library/typing.html#typing.TYPE_CHECKING) | Type hints for IDE support and static analysis | Python standard library |

## Releasing

This project uses [Semantic Versioning](https://semver.org/) (`vMAJOR.MINOR.PATCH`):

- **MAJOR** (`v1.0.0`, `v2.0.0`): Breaking API changes
- **MINOR** (`v0.3.0`, `v0.4.0`): New features, backward-compatible
- **PATCH** (`v0.3.1`, `v0.3.2`): Bug fixes, minor corrections

The version comes from the git tag. To publish a new version to
[PyPI](https://pypi.org/project/geometry-generator/):

1. Commit and push to `main`
2. Tag and push:
   ```bash
   git tag -a vMAJOR.MINOR.PATCH -m "Release vMAJOR.MINOR.PATCH"
   git push origin vMAJOR.MINOR.PATCH
   ```

The GitHub Actions workflow will automatically build and publish to PyPI via Trusted Publishing.

## License

GNU General Public License v3.0 or later. See [LICENSE](LICENSE) for the
complete license terms.
