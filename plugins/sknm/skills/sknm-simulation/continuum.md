# Comparing with the continuum models (monodomain, bidomain)

The paper's second half solves the same sheet with the homogenized continuum models on a mesh
finer than a cell (10 µm elements for 16 µm cells, `dt` 0.01 ms; the examples use 8 µm, two
elements per cell). sknm does not depend on these: the machinery is the example module
`examples/bidomain.py`, which uses dolfinx and fenicsx-beat ≥ 0.6 (`beat.BidomainModel`,
`beat.MonodomainModel`) for the PDE and sknm's own `base_model_IM` for the membrane. It is example
code in a checkout, not part of the installed package: check its signatures and docstrings before
calling it (`python -c "import bidomain, inspect; print(inspect.signature(bidomain.run))"`).
The fenicsx-beat side (meshes, conductivities, its own solvers) is covered by the beat-simulation
skill, or https://finsberg.github.io/fenicsx-beat.

## Environment

dolfinx is installed from a container image or conda, not pip; then fenicsx-beat
(`python -m pip install "fenicsx-beat>=0.6"`) and sknm from a checkout
(`python -m pip install -e ".[examples]"`). Ask before installing any of them. Check:

```bash
python -c "import dolfinx, beat; print(dolfinx.__version__, hasattr(beat, 'BidomainModel'))"
```

In the official dolfinx containers, and environments built on them, dolfinx itself is found
through `PYTHONPATH`. To import the
example modules from your own script, **prepend** the examples folder; never overwrite the
variable, or dolfinx disappears (and the example scripts then exit with code 0 after printing
that dolfinx is missing):

```bash
export PYTHONPATH="$PWD/examples:$PYTHONPATH"
python -c "import dolfinx, bidomain; print(bidomain.available())"   # must print True
```

## One point: a network model against monodomain and bidomain

Run the network side with your own script (the SKILL.md Step 4 pattern), so that you control `dt`
and can check the states, and the continuum side with `bidomain.run`:

```python
import bidomain  # examples/bidomain.py, with examples/ on PYTHONPATH
import numpy as np

from sknm import Simulation, analysis, presets
from sknm.membrane import base_model_IM, from_gotranx
from sknm.units import ms


def network_velocity(alpha, variant="sknm", dt=0.02 * ms, nx=40, ny=40):
    network = presets.hipsc_sheet(nx, ny, alpha=alpha)
    sim = Simulation(network, from_gotranx(base_model_IM), variant=variant, dt=dt)
    sim.set_parameter("stim_amplitude", presets.hipsc_stimulus_amplitude(nx, ny))
    path = presets.hipsc_conduction_path(nx, ny, alpha=alpha)
    recorder = analysis.ActivationRecorder(
        sim, threshold=presets.HIPSC_THRESHOLD, stop_when_activated=path.end
    )
    sim.run(50 * ms, record=(), callback=recorder)
    assert np.isfinite(sim.states).all()
    return analysis.conduction_velocity(recorder, path).m_as("cm/s")


mono = bidomain.run(bidomain.BidomainSetup(alpha=1.0, delta_e=0.2), "monodomain")
print(network_velocity(1.0), network_velocity(1.0, dt=0.01 * ms), mono.conduction_velocity)
```

Measured on the paper's 40×40 sheet (δe = 0.2, γ = 0), in cm/s; the network at 0.02 / 0.01 ms
and extrapolated to `dt` → 0 (first order: 2 × v(dt/2) − v(dt)), the continuum at 8 µm, 0.01 ms:

| α | SKNM | KNM | monodomain | bidomain |
|---|---|---|---|---|
| 1 | 3.738 / 3.749 → 3.759 | the same as SKNM | 3.763 (25 s) | 3.763 (30 s) |
| 4 | 8.143 / 8.190 → 8.237 | 8.251 / 8.285 → 8.319 | 8.224 (26 s) | 8.313 (30 s) |

- **Most of the raw difference is the network's time step.** At 0.02 ms SKNM is 0.7 % (α = 1)
  and 1.0 % (α = 4) below monodomain; extrapolated, the differences are −0.10 % and +0.16 %, about
  the continuum's own resolution (its velocity is resolved to the probes' time step, about 0.1 %,
  and its mesh was not refined). Compare at equal `dt` (0.01 ms) or extrapolate, and say which;
  do not report the 0.02 ms difference as a model difference. (The paper sets its network
  figures at 0.02 ms beside its continuum figures at 0.01 ms; say so if you follow it.)
- **Pair like with like.** On a uniform sheet of square cells everything coincides: KNM equals
  SKNM, and bidomain equals monodomain (one ratio relates the intra- and extracellular
  conductivities everywhere). With elongated cells or gap junction variation both pairs part:
  at α = 4 SKNM is 1.3 % below KNM and monodomain 1.1 % below bidomain. KNM against bidomain is
  the comparison of the two full models (α = 4, extrapolated: +0.08 %), SKNM against monodomain
  that of the two reduced ones; SKNM against bidomain mixes a model reduction into the result.
- **Units differ between the routes**: `bidomain.run(...).conduction_velocity` is a float in cm/s;
  `analysis.conduction_velocity` returns a pint quantity (`.m_as("cm/s")` above).
  `common.measure_conduction_velocity(common.Setup(...), "sknm")` also returns a float, but runs
  only the preset sheet and gives no access to the simulation, so the checks in SKILL.md Step 5
  cannot be made on it.
- `bidomain.BidomainSetup` takes the same `alpha`, `delta_e`, `gamma`, `nx`, `ny` as the network
  presets, and `dt` (0.01 ms), `t_end` (50 ms) and `element_size` (8e-4 cm, rounded to divide the
  cell); `alpha` elongates the cells along x, the direction of the path, as in the network.
- Both sides measure between columns 9 and 34 (the preset conduction path), so the sheet must be
  at least 35 cells wide.
- `bidomain.run` returns a `Measurement` (`conduction_velocity` in cm/s, `upstroke_rate` in V/s,
  `start_time` and `end_time` in ms, `peak_potential` in mV) and stops when the wave reaches the
  far probe; it raises `ValueError` if the wave never arrives. Check the continuum run as you
  check the network one: `peak_potential` well above the threshold (a run where nothing
  propagates still depolarizes a little), `start_time` < `end_time`, and a velocity in the
  network's range.
- **Gap junction variation (γ > 0) is not the same cell network in both.** The continuum examples
  read the reference's own 1600 per-cell draws (`examples/data/`); a network draws one value per
  connection (3120 on 40×40) from a seed. The curves are comparable; a single point is not a
  one-to-one comparison of identical cells.

## A whole figure

`python examples/fig07_continuum_anisotropy.py` (and 6, 8, 9) sweep many points, each a
continuum solve of half a minute or more, and run for hours at the full sample. Results are
cached in `examples/results/` ([examples.md](examples.md)). Ask before starting one; for a quick
answer compute the one or two points the user cares about as above.
