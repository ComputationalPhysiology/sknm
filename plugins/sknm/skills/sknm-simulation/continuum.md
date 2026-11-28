# Comparing with the continuum models (monodomain, bidomain)

The paper's second half solves the same sheet with the homogenized continuum models on a mesh
finer than a cell (8 µm elements for 16 µm cells, `dt` 0.01 ms). sknm does not depend on these:
the machinery is the example module `examples/bidomain.py`, which uses dolfinx and fenicsx-beat
≥ 0.6 (`beat.BidomainModel`, `beat.MonodomainModel`) for the PDE and sknm's own
`base_model_IM` for the membrane. The fenicsx-beat side (meshes, conductivities, its own solvers)
is covered by the beat-simulation skill, or https://finsberg.github.io/fenicsx-beat.

## Environment

dolfinx is installed from a container image or conda, not pip; then fenicsx-beat
(`python -m pip install "fenicsx-beat>=0.6"`) and sknm from a checkout
(`python -m pip install -e ".[examples]"`). Ask before installing any of them. Check:

```bash
python -c "import dolfinx, beat; print(dolfinx.__version__, hasattr(beat, 'BidomainModel'))"
```

In the official dolfinx containers, dolfinx itself is found through `PYTHONPATH`. To import the
example modules from your own script, **prepend** the examples folder; never overwrite the
variable, or dolfinx disappears (and the example scripts then exit with code 0 after printing
that dolfinx is missing):

```bash
export PYTHONPATH="$PWD/examples:$PYTHONPATH"
python -c "import dolfinx, bidomain; print(bidomain.available())"   # must print True
```

## One point: SKNM against monodomain and bidomain

```python
import bidomain
import common

network_cv = common.measure_conduction_velocity(common.Setup(alpha=1.0, delta_e=0.2), "sknm")
mono = bidomain.run(bidomain.BidomainSetup(alpha=1.0, delta_e=0.2), "monodomain")
bi = bidomain.run(bidomain.BidomainSetup(alpha=1.0, delta_e=0.2), "bidomain")
print(network_cv, mono.conduction_velocity, bi.conduction_velocity)  # all floats in cm/s
```

Measured on the paper's 40×40 sheet (α = 1, δe = 0.2): SKNM 3.738 cm/s (3 s), monodomain
3.763 cm/s (25 s), bidomain 3.763 cm/s (29 s). On this uniform, isotropic sheet the bidomain
model reduces exactly to the monodomain one (one ratio relates the intra- and extracellular
conductivities everywhere), so the two agree to the precision of the linear solves. With
non-square cells or gap junction variation that no longer holds, and figures 7–9 measure how far
they part.

- **Units differ between the routes**: `common.measure_conduction_velocity` and
  `bidomain.run(...).conduction_velocity` return floats in cm/s; `analysis.conduction_velocity`
  (your own script, SKILL.md Step 4) returns a pint quantity: use `.m_as("cm/s")` before
  comparing. The `common` helper runs only the preset sheet at the setup's `dt`; write your own
  script (Step 4) for anything else.
- `common.Setup` (network) and `bidomain.BidomainSetup` (continuum) take the same `alpha`,
  `delta_e`, `gamma`, `nx`, `ny`; their `dt` differ on purpose (0.02 ms and the reference's
  0.01 ms).
- Both measure between columns 9 and 34 (the preset conduction path), so the sheet must be at
  least 35 cells wide.
- `bidomain.run` returns a `Measurement` (`conduction_velocity`, `upstroke_rate`, `start_time`,
  `end_time`, `peak_potential`) and stops when the wave reaches the far probe; it raises
  `ValueError` if the wave never arrives.
- `BidomainSetup` also takes `dt` (0.01 ms), `t_end` (50 ms) and `element_size` (8e-4 cm,
  rounded to divide the cell); `alpha` elongates the cells along x, the direction of the path, as
  in the network, so α = 4 is a like-for-like comparison.
- **Separate model difference from discretization.** SKNM at 0.02 ms carries its own
  time-step error (−0.7 % on the preset sheet), the same size as the model difference. Measured
  (SKNM at 0.02 / 0.01 ms against monodomain): α = 1: 3.738 / 3.749 against 3.763 cm/s; α = 4:
  8.143 / 8.190 against 8.224 cm/s. So SKNM is 0.7–1.0 % below monodomain at 0.02 ms but only
  0.4 % at 0.01 ms. Compare at 0.01 ms (`common.Setup(dt=0.01)`), or extrapolate (first order:
  converged ≈ 2 × v(dt/2) − v(dt)), and say which. The continuum side is fixed at the reference's
  resolution (8 µm, 0.01 ms); refining it (`element_size`, `dt`) costs much more and is a separate
  check. Its velocity is resolved to the probes' time step (about 0.1 % here).
- **Gap junction variation (γ > 0) is not the same tissue in both.** The continuum examples read
  the reference's own 1600 per-cell draws (`examples/data/`), the network examples draw 1560
  per-connection values from a seed. The curves are comparable; a single point is not a
  one-to-one comparison of identical tissue.

## A whole figure

`python examples/fig07_continuum_anisotropy.py` (and 6, 8, 9) sweep many points, each a
continuum solve of half a minute or more, and run for hours at the full sample. Results are
cached in `examples/results/` ([examples.md](examples.md)). Ask before starting one; for a quick
answer compute the one or two points the user cares about as above.
