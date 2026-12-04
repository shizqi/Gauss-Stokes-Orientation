# Optional surface reconstruction

The GS program outputs oriented points. For a triangulated surface, install
[PoissonRecon](https://github.com/mkazhdan/PoissonRecon) separately, following that
project's build instructions and license. Its source and executable are not
redistributed here.

After inspecting the orientation diagnostics and normal directions:

```bash
gs-orient cloud.ply --output results/cloud
PoissonRecon --in results/cloud.ply --out results/cloud_mesh.ply \
  --depth 10 --pointWeight 2 --samplesPerNode 1.5 --scale 1.1 \
  --parallel 2
```

The depth, point weight, samples per node and scale are the geometric settings
used with the selected experiment outputs. In the validated PoissonRecon 18.76
build, `--parallel 2` selects serial execution; check the executable's help for
other versions. That build does not accept `--threads`. Its parallel modes may
use the host's hardware thread count, which can introduce substantial overhead
on a shared machine even for small inputs. The serial command is a portable
smoke-test example for that build, not a benchmark timing configuration.

For a smaller preview, use `--depth 6`. The oriented PLY stores
`x,y,z,nx,ny,nz` as double-precision scalar properties.
No colors, input connectivity or ground-truth normals are needed.

Poisson reconstruction has its own time/memory cost and can create closed surfaces
across holes or unobserved regions. A finite mesh alone does not establish
reconstruction accuracy. Inspect both the input normal field and the mesh.
