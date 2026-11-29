# The paper's figures: example scripts

Each script in `examples/` (in a checkout, not in the pip package) reproduces one figure of the
paper, writes it to `examples/figures/` and prints the numbers it plotted. Each is also a page of
the documentation site (https://computationalphysiology.github.io/sknm), where the network and β
pages are executed.

| Script | Reproduces | Needs |
|---|---|---|
| `fig02_travelling_wave.py` | Figure 2: wave snapshots on 40×40 cells, KNM against SKNM | `examples` extra |
| `fig03_anisotropy.py` | Figure 3: conduction velocity against cell length-to-width ratio | `examples` extra |
| `fig04_gap_junction_variation.py` | Figures 4 and S2: velocity against gap junction variation | `examples` extra |
| `fig05_sources_of_difference.py` | Figure 5: the two factors that make KNM and SKNM differ | `examples` extra |
| `fig06_continuum_travelling_wave.py` | Figure 6: the same wave as bidomain and monodomain | dolfinx, fenicsx-beat ≥ 0.6 |
| `fig07_continuum_anisotropy.py` | Figure 7: Figure 3 for the continuum models | dolfinx, fenicsx-beat ≥ 0.6 |
| `fig08_continuum_gap_junction_variation.py` | Figure 8: Figure 4 for the continuum models | dolfinx, fenicsx-beat ≥ 0.6 |
| `fig09_continuum_sources_of_difference.py` | Figure 9: Figure 5 for the continuum models | dolfinx, fenicsx-beat ≥ 0.6 |
| `fig10_beta_travelling_wave.py` | Figure 10: wave snapshots on 15×15 β cells | `examples` extra |
| `fig11_beta_variable_coupling.py` | Figure 11: the same at γ = 1 and 2 % extracellular volume | `examples` extra |
| `fig12_beta_gap_junction_variation.py` | Figures 12 and S1: β velocity against gap junction variation | `examples` extra |

Run them as scripts from the checkout's root (`python examples/fig03_anisotropy.py`); they import
their neighbours `common.py`, `plotting.py` and, for figures 6–9, `bidomain.py`. A continuum
script without dolfinx and fenicsx-beat prints what is missing and exits with code **0**, so a
batch job reports success with no figure written: check the output, not the exit code.

## Environment variables

They are environment variables rather than options because each script also runs as a notebook,
whose command line is the kernel's.

| Variable | Effect |
|---|---|
| `SKNM_EXAMPLES_FULL=1` | the paper's whole sample; by default every other point of a sweep (points are dropped, never made cheaper, so a full run adds markers rather than moving them) |
| `SKNM_EXAMPLES_NO_CACHE=1` | recompute every point, ignoring and overwriting `examples/results/` |
| `SKNM_EXAMPLES_OUTPUT_DIR=path` | where the figure is written (default `examples/figures/`) |

```bash
python examples/fig03_anisotropy.py                       # reduced sample
SKNM_EXAMPLES_FULL=1 python examples/fig03_anisotropy.py  # the paper's whole sample
```

In PowerShell:

```powershell
$env:SKNM_EXAMPLES_FULL = "1"; python examples/fig03_anisotropy.py
Remove-Item Env:SKNM_EXAMPLES_FULL
```

## Cache

Results are cached under `examples/results/`, keyed on the parameters of each run and on
`sknm.__version__`. A new release therefore clears the cache, but a change to sknm's code under the
same version (an editable install, a local branch) does not: set `SKNM_EXAMPLES_NO_CACHE=1` or
delete the folder after one, or the figure shows old numbers.

## How close to the paper

- Every plotted point is computed on the paper's 40×40 (or 15×15) sheet at the paper's step:
  0.02 ms for the network figures, 0.01 ms (and 8 µm elements, finer than the paper's 10 µm) for
  the continuum figures 6–9.
- The network cardiac figures draw their own gap junction variation from a fixed seed (one draw
  per connection), not the paper's random numbers: the velocity moves by about 2 %, so curves sit
  very close to the published ones rather than on top of them. The continuum figures read the
  reference's own 1600 per-cell draws from `examples/data/`.
- The β figures read the authors' own 420 draws from `examples/data/`, because on 15×15 cells the
  draws move the velocity by about 20 % at γ = 1.
- No number the test suite asserts depends on the draws: every published target is at γ = 0.

## Cost

`fig03_anisotropy.py` takes about a minute at the reduced sample (the README's figure); the other
network scripts are of the same order or longer (fig04 and fig05 run several variants per point).
One continuum point on the 40×40 sheet takes about half a minute (monodomain 25 s, bidomain 30 s
here, at α = 1 as at α = 4); the continuum scripts sweep many points and run for hours, so for a
quick comparison compute single points ([continuum.md](continuum.md)) and ask before starting a full
sweep.
