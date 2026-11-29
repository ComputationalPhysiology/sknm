# Measuring: activation, conduction velocity, maximal upstroke velocity, traces

## Activation times and conduction velocity

```python
from sknm import analysis, presets

path = presets.hipsc_conduction_path(nx, ny, alpha=1.0)
recorder = analysis.ActivationRecorder(
    sim, threshold=presets.HIPSC_THRESHOLD, stop_when_activated=path.end
)
sim.run(50 * ms, record=(), callback=recorder)

velocity = analysis.conduction_velocity(recorder, path)  # a pint quantity
velocity.m_as("cm/s")  # a float in cm/s
recorder.activation_time  # per cell, ms
recorder.max_upstroke_velocity[presets.hipsc_centre_cell(nx, ny)]  # V/s
```

- `ActivationRecorder` is a callback: it watches every step and records, for each cell, the first
  time its membrane potential crosses `threshold` upwards and its maximal upstroke velocity.
- **`threshold` has no default.** Use `presets.HIPSC_THRESHOLD` (−20 mV) or
  `presets.BETA_THRESHOLD` (−50 mV); for another model, a value well above rest and below the
  action potential's peak. The cardiac threshold never activates a β cell: the propagating action
  potential peaks near −28 mV (−19.5 mV only in the stimulated cells).
- `stop_when_activated` takes a cell index (or several): the run stops when they have activated,
  instead of at `t_end`. On the preset hiPSC sheet the far end of the path activates at about
  37 ms of the 50.
- `conduction_velocity(recorder, path)` is the path's distance over the difference in activation
  time between its two cells. It raises `ValueError` when either cell did not reach the
  threshold (conduction block, a run too short, or the wrong threshold): catch it in a sweep and
  record a block rather than a number.
- Activation times are resolved to one step (no interpolation), so a short path gives a coarse
  velocity: the preset path (25 cells, about 10.7 ms of travel) resolves it to about 0.2 % at
  `dt = 0.02 * ms`.
- Build the recorder after setting the initial condition: it takes the current membrane potential
  as its starting point.

## Traces

```python
result = sim.run(
    50 * ms, record_every=1 * ms, record=("v", "cc")
)  # cc: cytosolic calcium of base_model_IM
result.t  # sample times, ms (a bare array)
result.v  # membrane potential, one row per cell, one column per sample
result.traces["cc"]
```

- `record` defaults to `("v",)`: the membrane potential, whatever the model calls it, every
  `record_every` (default 1 ms). That is `n_cells × n_samples` floats: 12.8 MB for 1600 cells over
  1000 samples, but gigabytes for 10⁵ cells over seconds. Pass `record=()` when only the
  recorder's numbers are needed, and a larger `record_every` otherwise.
- `"u_e"` is the extracellular potential: available for KNM (and zero for SKNM(uₑ=0)). Under SKNM
  `result.u_e` and `sim.extracellular_potential` are `None`, without an error.
- Any other name must be a state of the membrane model.
- The first sample is the state before the first step; for `"u_e"` it is `nan`, since no solve has
  run yet (use `numpy.nanmax`, or drop the first column).

## Times

`sim.t` and `result.t` are bare numbers in milliseconds. `run(t_end)` runs **to** `t_end`
measured from the start; a second `run(60 * ms)` continues from where the first stopped, and a
`t_end` before the current time raises `ValueError`.
