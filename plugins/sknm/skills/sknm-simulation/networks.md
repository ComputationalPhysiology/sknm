# Networks, variants and solvers

A `CellNetwork` holds the cells (membrane area, extracellular volume fraction), the connections
between them (length, cross-section, gap junction conductance `Gg`) and the intra- and
extracellular conductivities. It is frozen: changing conductances returns a new network
(`CellNetwork.with_conductances`).

## Preset sheets (the paper's setups)

| | hiPSC-CM | β cell |
|---|---|---|
| Network | `presets.hipsc_sheet(nx=40, ny=40, alpha=1.0, delta_e=0.2, Gg=...)` | `presets.beta_sheet(nx=15, ny=15, delta_e=0.5, Gg=...)` |
| Membrane model | `from_gotranx(base_model_IM)` | `presets.beta_membrane_model()` |
| Stimulus | `sim.set_parameter("stim_amplitude", presets.hipsc_stimulus_amplitude(nx, ny))` | `sim.set_parameter("gkatpbar", presets.beta_stimulus_conductance(nx, ny))` |
| Conduction path | `presets.hipsc_conduction_path(nx, ny, alpha=...)` (columns 9 → 34) | `presets.beta_conduction_path(nx, ny)` (columns 4 → 12) |
| Threshold | `presets.HIPSC_THRESHOLD` (−20 mV) | `presets.BETA_THRESHOLD` (−50 mV) |
| Run to | 50 ms (the far end activates at about 37 ms; 34 ms at ¼ of `Gg`) | 1000 ms |
| Gap junction conductance | `presets.GAP_JUNCTION_CONDUCTANCE` (2e-4 mS) | `presets.BETA_GAP_JUNCTION_CONDUCTANCE` (2e-7 mS) |
| Velocity (README) | 3.73 cm/s | 0.0243 cm/s |

The hiPSC stimulus raises an injected current on two columns by eleven rows at the left edge; the
β stimulus halves the K-ATP conductance on a 2 × 5 block. Both are membrane parameters, set per
cell with `set_parameter`; there is no stimulus object.

**Anisotropy α** (cell length-to-width ratio) changes the cell size at a fixed volume of about
4 pL (`presets.hipsc_cell_size(alpha)`; the paper's values are in `presets.CELL_DIMENSIONS`: 1,
1.5, 2, 3, 4, but any positive α works). Cells are elongated along x, the direction of the
preset conduction path, so α > 1 measures conduction along the cells (α = 4: SKNM 8.14, KNM
8.25 cm/s). Pass the same `alpha` to the sheet and to the conduction path: the preset path joins
the same two cells for every α, but its distance is 25 cell lengths, so a mismatch puts the
velocity out by the ratio of the cell lengths (2.5× between α = 1 and α = 4) with no error.

**Gap junction strength**: scale the preset constant, for example
`presets.hipsc_sheet(40, 40, Gg=0.5 * presets.GAP_JUNCTION_CONDUCTANCE)`. On the preset hiPSC
sheet the velocity goes roughly as √`Gg`: 3.74, 2.60 and 1.88 cm/s at 1, ½ and ¼ of it.

**Extracellular fraction δe** sets the cell's depth (`lz = (1 + delta_e) * ly`) and the
extracellular conductance. The paper uses 0.5, 0.2, 0.1 and 0.02.

## Your own sheet, strand or graph

```python
from sknm import Connection, chain, from_edges, sheet
from sknm.units import cm, mS, uF, uS, um

network = sheet(
    20,
    10,
    lx=16 * um,
    ly=16 * um,
    lz=19.2 * um,
    delta_e=0.2,
    sigma_i=4.0 * mS / cm,
    sigma_e=20.0 * mS / cm,
    Gg=2e-4 * mS,
    Cm=1.0 * uF / cm**2,
)
strand = chain(
    50,
    lx=100 * um,
    ly=20 * um,
    lz=20 * um,
    delta_e=0.2,
    sigma_i=4.0 * mS / cm,
    sigma_e=20.0 * mS / cm,
    Gg=0.2 * uS,
)
pair = from_edges(
    [Connection((0, 1), length=16 * um, cross_section=16 * um * 19.2 * um, Gg=0.2 * uS)],
    membrane_area=1.8e-5 * cm**2,
    delta_e=0.2,
    sigma_i=4.0 * mS / cm,
    sigma_e=20.0 * mS / cm,
)
```

`sheet` numbers cells row-major (`index = row * nx + column`) and connects each to its four
neighbours. `membrane_area` defaults to the box's surface; pass it to match a membrane model's
capacitance ([membrane.md](membrane.md)). With a hand-built network you choose three things the
presets give you:

- **The stimulus**: an array with one value per cell for the membrane model's stimulus parameter,
  for example amplitude 20 on the first two columns and 0 elsewhere.
- **The conduction path**: `analysis.ConductionPath(start=..., end=..., distance=...)`, two cell
  indices and the distance between them as a length (cells between them times the cell size).
  It stores and prints the distance as a bare number in cm (`0.04` for the preset 40×40 path).
  The preset paths need a sheet at least 35 (hiPSC) or 13 (β) cells wide.
- **The threshold**, for the cell type.

Keep the path well away from the stimulus and from the far edge, and the stimulus a small part of
the edge it is on. The velocity depends on the geometry, not only on the cells (hiPSC model,
bundled settings): 3.738 cm/s on the preset 40×40 path (columns 9 → 34); 3.99 cm/s on columns
20 → 34, which ends at the far edge; 4.10 cm/s on a 60×20 sheet, where the stimulus covers 11 of
the 20 rows; 7.27 cm/s on a 20×20 sheet between columns 9 and 19. Compare like with like, and
use the preset 40×40 sheet for the paper's numbers.

## Gap junction variation

```python
import numpy as np

draws = np.random.default_rng(0).random(network.n_connections)  # once, reused for every point
varied = network.with_conductances(presets.vary_conductances(network, 0.6, draws))
```

`vary_conductances(network, gamma, draws)` spreads each connection's conductance uniformly over
`[1 - gamma, 1 + gamma]` times its nominal value. Make the draws once and reuse them for every γ
and every variant, as the paper does, so the curves are comparable point for point. The velocity
depends on the draws: by about 2 % on the 40×40 hiPSC sheet, by about 20 % on the 15×15 β sheet
at γ = 1. Report the seed, and for a claim that depends on γ, run several seeds.

`network.lam` is the single extracellular-to-intracellular conductance ratio SKNM assumes, and
`network.conductance_misfit()` how badly that assumption fails: 0 on a uniform sheet of square
cells, but not on one of elongated cells, nor with gap junction variation. A large misfit is where
SKNM and KNM part.

## Model variants

`Simulation(network, model, variant=Variant.SKNM)`; also `Variant.KNM`, `Variant.SKNM_UE0`, or the
strings `"sknm"`, `"knm"`, `"sknm_ue0"`.

| | KNM | SKNM | SKNM(uₑ=0) |
|---|---|---|---|
| Unknowns | membrane and extracellular potential (2N − grounded) | membrane potential (N) | membrane potential (N) |
| Extracellular potential | `sim.extracellular_potential`, `record=("u_e",)` | not available (`None`) | zero |
| Uniform preset sheet, α = 1 (velocity, run time) | 3.738 cm/s, 2.6 s | 3.738 cm/s, 2.7 s | 3.802 cm/s, 2.8 s |
| Uniform preset sheet, α = 4 | 8.25 cm/s | 8.14 cm/s | |
| γ = 1, δe = 0.02 (seed 0) | 2.94 cm/s | 2.75 cm/s | 3.30 cm/s |

KNM pins the extracellular potential of one cell per connected component (`ground`); the default,
the lowest-numbered cell of each component, is right unless the user wants a particular reference.

## Linear solvers

`solver="direct"` (default; sparse LU, factorized on the first step and reused, since the matrix
does not change), `solver="cg"` or `solver="bicgstab"` (iterative, `rtol=1e-6`, `maxiter=1000`,
no preconditioner; pass `CGSolver(rtol=..., atol=..., maxiter=..., preconditioner=...)` or
`BiCGSTABSolver(...)` to change them). Iterative solvers raise
`ConvergenceError` when they do not converge. On the 40×40 sheet direct is as fast or faster
(KNM: direct 2.6 s, CG 8.8 s); consider an iterative solver only for networks too large to
factorize.
