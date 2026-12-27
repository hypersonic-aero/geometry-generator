# geometry-generator

Exact 2D profiles of canonical high-speed test geometries, and a CLI that writes their moldlines.

Each profile is parametrized by arc length s from the stagnation point and gives
points, unit tangents, unit normals and curvature at any s, exactly.

| Geometry | CLI |
|---|---|
| Blunted flat plate | `geometry plate` |
| Blunted wedge (planar) | `geometry wedge` |
| Sphere-cone (axisymmetric) | `geometry cone` |
| Spherically blunted tangent ogive (axisymmetric), optional cylinder | `geometry tangent-ogive` |
| Spherically blunted [von Karman ogive](von-karman.md) (axisymmetric), cut with a flat base | `geometry von-karman` |

Any of them can be made a [wavy wall](perturbation.md): a smooth Fourier perturbation
along the body's normal over an axial range, given in the same geometry file.

## Quick start

```bash
geometry cone init             # write geometry.toml
geometry cone run              # write the moldline next to the config
```

`geometry cone init --wavy` writes the same file with a wavy wall.

See [Installation](installation.md) to get started. More documentation will follow.
