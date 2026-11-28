# Gotchas

Each entry: what happens, why, what to do instead. The comment under each says how it was
checked (sknm 0.1.1, gotranx 2.11, dolfinx 0.11 with fenicsx-beat, Linux).

## A bare number is refused

**What happens:** `TypeError: dt must be a quantity with units of time ...` for `dt=0.02`, a
threshold, a length or a conductance. The message's example unit (`16 * um`) does not always fit
the argument.
**Why:** every dimensional argument carries a unit, so a value in the wrong unit cannot slip
through.
**Do instead:** `from sknm.units import ms, mV, um, cm, mS, uS, fF` and write `0.02 * ms`,
`-20 * mV`. Dimensionless arguments (`alpha`, `delta_e`, `gamma`) are bare numbers.
<!-- verified: Simulation(dt=0.02) and ActivationRecorder(threshold=-20) both raise TypeError with "for example `16 * um`" -->

## `set_parameter` drops units without a word

**What happens:** `sim.set_parameter("stim_amplitude", 20000 * uV)` stores 20000, not 20.
**Why:** membrane parameters carry no unit in sknm; a value is in the membrane model's own
convention, and a quantity's magnitude is taken as it is.
**Do instead:** pass bare numbers in the model's units (read them in the `.ode` file or the
generated module's `init_parameter_values`).
<!-- verified: set_parameter with 20 * mV stored 20, with 20000 * uV stored 20000 (base_model_IM) -->

## No activation, or every cell activated at once

**What happens:** `conduction_velocity` raises `ValueError: cell ... did not reach the
threshold`, or all cells activate at the same time.
**Why:** `ActivationRecorder` has no default threshold, and the right one depends on the cell: a
β action potential peaks near −19.5 mV, so the cardiac −20 mV never activates it. A CellML model's
own stimulus, left at its default amplitude, fires in every cell (ten Tusscher 2006: all 400 cells
of a 40×10 sheet at 10.9 ms).
**Do instead:** `presets.HIPSC_THRESHOLD` / `presets.BETA_THRESHOLD`, or a value between rest and
peak for another model; set the model's stimulus amplitude to zero except on the stimulated
cells. In a sweep, catch the `ValueError` and record a conduction block.
<!-- verified: ValueError from conduction_velocity when the path end never activated (rush_larsen_2 runs); TP06 epi from odezoo in a 40x10 sheet with the default stimulus -->

## A capacitance mismatch: refused, or silently the wrong speed

**What happens:** `Simulation` raises `ValueError: the membrane model's capacitance of ... is not
cell ...'s ...`; or, worse, a wave at a plausible but wrong speed.
**Why:** a model whose voltage equation divides by an absolute capacitance (`PBM`: 5300 fF) must
agree with the network's `Cm × membrane_area`. sknm checks it only when the model declares its
capacitance (`from_gotranx(..., capacitance=...)`).
**Do instead:** declare the capacitance of such a model, and build the network with a matching
`membrane_area` or `Cm` (the error message gives the `Cm` to use). Models in currents per
capacitance (`base_model_IM`, ten Tusscher) have nothing to declare. Use
`check_capacitance=False` only for a deliberate mismatch.
<!-- verified: src/sknm/simulation.py _check_capacitance (skips when capacitance is None); presets.beta_membrane_model declares 5300 fF -->

## `rush_larsen_2` blows up for the hiPSC model

**What happens:** non-finite states within the first milliseconds and no activation, at
`dt` = 0.01, 0.02, 0.025, 0.03 and 0.04 ms, with the hiPSC model generated with `rush_larsen_2`.
**Why:** `rush_larsen_2` steps every state that is not a gate explicitly; in `base_model_IM` that
includes `csl`, the calcium of a small subsarcolemmal volume, which is stiff. `csl` and `V_m` go
non-finite first.
**Do instead:** keep the bundled `generalized_rush_larsen` (stable, −0.7 % velocity at 0.02 ms),
or, for accuracy, `hybrid_rush_larsen_2` with the detected gating states plus `csl` (stable to
0.04 ms, −0.14 % at 0.02 ms, 1.5× the cost) — see [membrane.md](membrane.md). For any model, try a
new scheme in one cell at the planned `dt` first. On the β sheet `rush_larsen_2` is fine.
<!-- verified: base_model_IM.ode regenerated with gotranx 2.11; preset 40x40 SKNM sheet at dt 0.04..0.005 per scheme against rush_larsen_2 at dt 0.001 (3.7647 cm/s); single cell, first non-finite at t = 0.16 ms (dt 0.02) and 2.5 ms (dt 0.01), states csl and V_m; beta 15x15 sheet against rush_larsen_2 at dt 0.0025 -->

## `splitting="strang"` raises

**What happens:** `NotImplementedError: only Godunov splitting is implemented ...`.
**Why:** Strang splitting would take two membrane half-steps per step, doubling the dominant cost,
and the paper's convergence study (Tables S1 and S4) justifies its time step for Godunov
splitting with a Rush–Larsen membrane step.
**Do instead:** Godunov (the default), and a smaller `dt` or a more accurate membrane scheme
([membrane.md](membrane.md)) when the error matters.
<!-- verified: src/sknm/simulation.py _check_splitting -->

## Your own `.ode`: the wrong tool, scheme or voltage name

**What happens:** `tools/generate_membrane_models.py` ignores your file; `from_gotranx` raises
`ValueError` (no function named after the scheme) or `KeyError: 'V_m'`.
**Why:** the tool regenerates only the two bundled models (its list of sources is fixed, although
some docstrings suggest otherwise); `from_gotranx` calls the function named by `scheme=`
(default `generalized_rush_larsen`) and looks up `v_name` (default `V_m`).
**Do instead:** `gotranx ode2py my_model.ode --scheme generalized_rush_larsen -o my_model.py`,
import it, and pass `v_name=` (and `scheme=` if you generated another scheme). Read the `.ode`
file: a model whose `V_m` is not the membrane potential would be followed silently.
<!-- verified: tools/generate_membrane_models.py SOURCES; sknm.membrane and from_gotranx docstrings; from_gotranx(tp06_epi) raised KeyError 'V_m' -->

## The velocity depends on the sheet, not only on the tissue

**What happens:** a hand-built sheet gives a very different velocity from the paper's, or
`ValueError: measuring between columns 9 and 34 needs a sheet at least 35 cells wide`.
**Why:** the preset paths measure between fixed columns (hiPSC 9 → 34, β 4 → 12). The wave speeds
up near the far edge and is not planar when the stimulus covers most of a short edge (hiPSC model:
3.738 cm/s on the preset 40×40 path, 3.99 cm/s on columns 20 → 34, 4.10 on a 60×20 sheet,
7.27 on a 20×20 sheet between columns 9 and 19). A path built for one α used with a sheet of
another gives a velocity out by up to a factor of two.
**Do instead:** keep the path several cells from the stimulus and from the far edge, build a
`ConductionPath` yourself for another size, and pass the same `alpha` to the sheet and the path.
<!-- verified: presets._conduction_path ValueError; SKNM runs on 12x12, 20x20, 40x40, 60x20 sheets with hand-built paths; ConductionPath docstring for the alpha mismatch -->

## `run(t_end)` is an end time, not a duration

**What happens:** a second `sim.run(50 * ms)` does nothing more, or raises `ValueError: t_end is
... before the simulation's current time`.
**Why:** `t_end` is measured from the start of the simulation.
**Do instead:** pass the absolute end time (`sim.run(sim.t * ms + 50 * ms)` to continue for 50 ms).
<!-- verified: run(3 ms) then run(2 ms) raised ValueError; Simulation.run docstring -->

## No extracellular potential under SKNM

**What happens:** `result.u_e` and `sim.extracellular_potential` are `None`; under KNM the first
`u_e` sample is `nan`.
**Why:** SKNM eliminates the extracellular potential rather than solving for it; and the first
sample is taken before any solve.
**Do instead:** run `Variant.KNM` to get uₑ, and skip the first sample.
<!-- verified: record=("v", "u_e") for each variant on a 6x6 sheet; Result.u_e docstring -->

## The example figures show old numbers

**What happens:** after changing sknm, a figure script prints the same numbers as before.
**Why:** `examples/results/` is keyed on the run's parameters, not on sknm's version or code.
**Do instead:** `SKNM_EXAMPLES_NO_CACHE=1`, or delete `examples/results/`. A reduced sample (every
other point) is the default; `SKNM_EXAMPLES_FULL=1` runs the paper's whole sample.
<!-- verified: README Examples section; examples/common.py options; fig03 reduced, no cache: 55 s -->

## Results with gap junction variation depend on the draws

**What happens:** the same γ gives a different velocity with another seed.
**Why:** each connection's conductance is drawn at random: about 2 % on the 40×40 hiPSC sheet,
about 20 % on the 15×15 β sheet at γ = 1.
**Do instead:** make the draws once and reuse them across γ and variants; report the seed; run
several seeds before drawing a conclusion from one γ.
<!-- verified: README; presets.vary_conductances docstring; KNM/SKNM at gamma 1, delta_e 0.02, seeds 0 and 1: 2.937/2.933 and 2.755/2.747 cm/s -->

## dolfinx disappears in the container, and the continuum script says nothing failed

**What happens:** `ModuleNotFoundError: No module named 'dolfinx'`, or a continuum figure script
prints that dolfinx is missing and exits with code 0, writing nothing.
**Why:** the dolfinx containers find dolfinx through `PYTHONPATH`; `PYTHONPATH=examples python ...`
replaces it. The figure scripts exit with 0 on a missing dependency on purpose.
**Do instead:** `export PYTHONPATH="$PWD/examples:$PYTHONPATH"`; check that the figure was written.
<!-- verified: PYTHONPATH=. made bidomain._AVAILABLE False in the dolfinx container; bidomain.require raises SystemExit(0) -->

## The `.ode` sources and the examples are not in the pip package

**What happens:** no `base_model_IM.ode` or `examples/` after `pip install sknm`.
**Why:** the wheel contains `src/sknm` only (with the generated membrane code).
**Do instead:** clone the repository for the figure scripts, the tools, or to regenerate a bundled
model with another scheme.
<!-- verified: pyproject.toml [tool.hatch.build.targets.wheel] packages = ["src/sknm"] -->
