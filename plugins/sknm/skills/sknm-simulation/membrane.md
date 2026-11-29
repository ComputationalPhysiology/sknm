# Membrane models, stimuli and the time step

A membrane model is any object with sknm's `MembraneModel` interface. In practice it is a
gotranx-generated numpy module wrapped with `from_gotranx(module, v_name=..., capacitance=...,
scheme=...)`. It advances every cell's states over one `dt` in a single vectorized call; the
network then solves for the membrane potential (Godunov splitting, the only splitting sknm has).

## The bundled models

| | `base_model_IM` | `PBM` | `fitzhugh_nagumo()` |
|---|---|---|---|
| Cell | hiPSC-derived cardiomyocyte | pancreatic β cell (phantom bursting model) | none (FitzHugh–Nagumo, no units) |
| States | 25 | 5 | 2 |
| Membrane potential | `V_m` (the `from_gotranx` default) | `v` | `v` |
| Voltage equation | `dV/dt = -I_tot`, no capacitance | `dv/dt = -I / Cm`, Cm = 5300 fF | dimensionless |
| Build it with | `from_gotranx(base_model_IM)` | `presets.beta_membrane_model()` | `fitzhugh_nagumo()` |
| Stimulus parameter | `stim_amplitude` (injected current; the preset uses 20) | `gkatpbar` (K-ATP conductance, halved to stimulate: 500 → 250) | `stim_amplitude` |
| Threshold | −20 mV | −50 mV (the propagating action potential peaks near −28 mV) | choose one |

Import them from `sknm.membrane`. The generated code is committed and contains only the
`generalized_rush_larsen` scheme; the `.ode` sources (`base_model_IM.ode`, `PBM.ode`) are in the
repository, not in the pip package.

## Stimulating cells

There is no stimulus object. A stimulus is a membrane parameter set per cell, with all timing
inside the model's own equations:

```python
import numpy as np

amplitude = np.zeros(network.n_cells)
amplitude[stimulated_cells] = 20.0
sim.set_parameter("stim_amplitude", amplitude)  # or one value for every cell
```

The value carries **no unit**: it is in the membrane model's own convention. Look up the name,
unit and default in the generated module (`init_parameter_values`) or the `.ode` file. A model
from CellML usually has its own periodic stimulus with a non-zero default amplitude: left alone,
it fires in **every** cell at once (ten Tusscher 2006 in a 40×10 sheet: all 400 cells activate at
10.9 ms). Set the amplitude to zero everywhere except the cells you stimulate, and check the
stimulus start, duration and period.

## Your own membrane model, or one from odezoo

1. Get the `.ode` file: the user's own, or a published model from odezoo (the odezoo-models and
   gotranx-odes skills cover both). odezoo has adult ventricular, atrial, Purkinje and sinoatrial
   models, no stem-cell or β-cell models. A CellML file needs converting first:

   ```bash
   odezoo fetch tentusscher_2006_epi -o models/
   gotranx cellml2ode models/tentusscher_2006_epi.cellml -o models/tentusscher_2006_epi.ode
   ```
2. Generate numpy code with the scheme `from_gotranx` will call (gotranx ≥ 2.1: older releases
   linearise `generalized_rush_larsen` less deeply, and the hiPSC model then blows up at 0.02 ms):

   ```bash
   gotranx ode2py models/tentusscher_2006_epi.ode --scheme generalized_rush_larsen -o tp06_epi.py
   ```

   `tools/generate_membrane_models.py` regenerates only the two bundled models (its list of
   sources and its scheme are fixed), although some docstrings and the `ValueError` that
   `from_gotranx` raises for a missing scheme point you to it.
3. Import the module and wrap it:

   ```python
   import tp06_epi  # the generated file, next to the script

   from sknm import from_gotranx

   model = from_gotranx(tp06_epi, v_name="V")
   ```

   - **`v_name`**: the name of the membrane potential state. The default is `V_m`; a model
     without a `V_m` state raises `KeyError`, but one whose `V_m` is something else would be
     followed silently, so always read the `.ode` file.
   - **`capacitance`**: declare it when the voltage equation divides by an **absolute**
     capacitance (`dv/dt = -I / Cm` with Cm in pF or fF, as in `PBM`). sknm then checks it
     against `network.Cm * network.membrane_area` and refuses a mismatch; fix it by building the
     network with a matching `membrane_area` or `Cm`. A model in currents per capacitance (A/F,
     as ten Tusscher, or `base_model_IM`) has nothing to declare. A model that divides by a
     capacitance you do not declare runs at the wrong speed without any error.
4. Build a network for the cell's size (adult ventricular cells are about 100 × 20 µm, not the
   hiPSC presets' 16 µm), a stimulus, a conduction path and a threshold
   ([networks.md](networks.md)). Example, verified: ten Tusscher 2006 (epicardial) on a 40×10
   sheet of 100 × 20 × 24 µm cells, δe = 0.2, `dt = 0.02 * ms`: 32 cm/s with `Gg = 0.5 * uS`,
   45 cm/s with `Gg = 2 * uS`, in under a second.

## Membrane scheme and time step

The membrane model steps with the simulation's `dt` (no substeps). The paper's `dt` is 0.02 ms;
its convergence study (Tables S1 and S4) justifies that step for a first-order Rush–Larsen
membrane step under operator splitting, which the bundled `generalized_rush_larsen` reproduces.
Another scheme gives numbers that are no longer comparable with those tables.
Measured on the preset sheets against a reference at a much smaller `dt`:

| hiPSC sheet, velocity error | 0.04 ms | 0.02 ms | 0.01 ms | 0.005 ms |
|---|---|---|---|---|
| `generalized_rush_larsen` (bundled) | −1.6 % | −0.7 % | −0.4 % | −0.2 % |
| `hybrid_rush_larsen_2`, stiff = gating states + `csl` | −0.5 % | −0.14 % | −0.05 % | −0.05 % |
| `rush_larsen_2` | non-finite | non-finite | non-finite | −0.05 % |

- `rush_larsen_2` steps every state that is not a gate with an explicit step. In
  `base_model_IM` that includes `csl` (calcium in a small subsarcolemmal volume), which is stiff:
  `csl` and `V_m` become non-finite within the first milliseconds at any `dt` ≥ 0.01 ms, in a
  single cell as on the sheet.
- `hybrid_rush_larsen_2` with the detected gating states **plus `csl`** is stable for every `dt`
  up to at least 0.04 ms and five times more accurate than the bundled scheme at 0.02 ms, for
  about 1.5× the cost (3.8 s vs 2.5 s). With the gating states alone it blows up exactly like
  `rush_larsen_2`: `csl` is the whole fix. Generate it from `base_model_IM.ode` (in a checkout,
  gotranx ≥ 2.10, the first release with these schemes and `gating_states`):

  ```python
  import gotranx
  import gotranx.cli.gotran2py
  from gotranx.linearization import gating_states

  ode = gotranx.load_ode("base_model_IM.ode")
  stiff = [*gating_states(ode), "csl"]
  code = gotranx.cli.gotran2py.get_code(
      ode, scheme=[gotranx.schemes.Scheme.hybrid_rush_larsen_2], stiff_states=stiff
  )
  ```

  and wrap the module with `from_gotranx(module, scheme="hybrid_rush_larsen_2")`.
- On the β sheet every scheme is stable and accurate (0.02 ms: +0.04 % for
  `generalized_rush_larsen`, −0.03 % for `rush_larsen_2`).
- Second order in the membrane step does not make the whole step second order (Godunov stays
  first order), but it can still reduce the error a lot at a given `dt`, as the table shows.
- For another model, try the scheme at the planned `dt` in one cell first, and check states stay
  finite; then compare the velocity at `dt` and `dt/2`.
