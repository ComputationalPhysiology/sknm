# Installing sknm

sknm needs Python 3.11 or later. Its runtime dependencies are numpy, scipy (≥ 1.12) and pint
(≥ 0.23); no compiler and no dolfinx.

```bash
python -m pip install sknm                 # the release on PyPI
python -m pip install "sknm[examples]"     # + matplotlib, for the figure scripts
```

From a checkout, for the figure scripts, the `.ode` sources of the bundled membrane models and
the tools (none of these are in the pip package, which holds `src/sknm` only):

```bash
git clone https://github.com/ComputationalPhysiology/sknm
cd sknm
python -m pip install -e ".[examples]"
```

Extras: `test` (pytest, pytest-cov, griffe, and gotranx on Python ≥ 3.12), `examples`
(matplotlib), `codegen` (gotranx ≥ 2.1, only to regenerate membrane model code), `docs` (mystmd,
jupytext and what the documentation site needs), `dev`, `all`.

Optional pieces, by what the plan needs:

| Need | Install | Check |
|---|---|---|
| Your own or an odezoo membrane model | `python -m pip install "gotranx>=2.1"` (and `odezoo`); ≥ 2.10 for `rush_larsen_2` and `hybrid_rush_larsen_2` (Python ≥ 3.12) | `python -c "import gotranx; print(gotranx.__version__)"` |
| The paper's figures | the `examples` extra, from a checkout | `python examples/fig03_anisotropy.py` |
| A continuum comparison | dolfinx (a container image or conda, not pip) and `python -m pip install "fenicsx-beat>=0.6"` | `python -c "import dolfinx, beat; print(hasattr(beat, 'BidomainModel'))"` |

Ask before installing anything; show the command and let the user run or approve it.

## Windows

sknm is pure Python, but its CI runs on Linux only (Python 3.11 to 3.13), so Windows and macOS
are untested. dolfinx does not install natively on Windows; a continuum comparison needs WSL or a
container. Environment variables for the figure scripts are
set differently in PowerShell ([examples.md](examples.md)).
