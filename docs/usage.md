# Usage

Model files, the command line and the Python API. Install and a first run are in the README.

## Models

A model is a TOML file: the instrument, the layers from the top, the substrate, and the free
parameters with their bounds.

```toml
[instrument]
wavelength = 1.5406    # Å
i0 = 1.0
background = 3e-8
sigma_q = 5e-4         # Gaussian resolution σ in q [Å⁻¹]; dq_over_q adds a term ∝ q
sample_length = 10.0   # mm, with beam_sigma (mm) for the footprint
beam_sigma = 0.04

[[layer]]
name = "film"
sld = [45.0, 1.5]      # 1e-6 Å⁻², [real, imaginary]; imaginary > 0 is absorption
thickness = 240.0      # Å
roughness = 6.0        # Å, of the interface above this layer

[[layer]]
name = "oxide"
material = "SiO2"      # or give the SLD from composition and density
density = 2.20         # g/cm³
thickness = 12.0
roughness = 3.0

[substrate]
material = "Si"
density = 2.33
roughness = 3.0

[fit]
"film.thickness" = [150.0, 350.0]
"film.sld" = [20.0, 80.0]
i0 = [0.5, 2.0]
log10_background = [-10.0, -5.0]
```

Free parameters: `<layer>.thickness`, `.roughness`, `.sld`, `.isld` for each named layer and
`substrate`; the instrument fields `i0`, `background`, `log10_background`, `tth_offset`, `sigma_q`,
`dq_over_q`, `kalpha2_ratio`, `sample_length`, `beam_sigma`.

## Command line

| Command | What it does |
|---|---|
| `reflectofit calc --model M -o out.dat` | model curve on a grid (`--grid tth:0.1:6:300`), optionally with Poisson counts |
| `reflectofit fit data.dat --model M` | least squares (`--method lsq`, `--trust 0.2` limits each start to ±20 %) or differential evolution (`--method de`); losses `log`, `raw`, `poisson`, `chi2` |
| `reflectofit score data.dat --model M` | every loss the data allow, with AIC and BIC for the likelihood ones |
| `reflectofit stitch 1.dat 2.dat -o all.dat` | join scans measured through different attenuators (`--method boundary` or `median`) |

Data files are text with 2θ in degrees (or q in Å⁻¹ with `--x q`), intensity and an optional error
column. With `--counts-scale S` the intensity is read as counts, S counts at R = 1; the Poisson loss
needs it.

## Python

```python
import numpy as np
from reflectosim import Instrument, Layer, Stack, forward, materials, tth_to_q

stack = Stack(
    [Layer(45 + 1.5j, 240, 6, "film"), Layer(materials.sld("SiO2", 2.20), 12, 3, "oxide")],
    Layer(materials.sld("Si", 2.33), roughness=3),
)
q = tth_to_q(np.linspace(0.1, 6, 300))
r = forward(q, stack, Instrument(sigma_q=5e-4, background=3e-8))
r_torch = forward(q, stack, backend="torch")  # differentiable, needs the torch extra
```


### Errors

`lsq` gives each parameter its standard error from the Jacobian at the end of the fit. A parameter that
ended on a bound is held there: it is listed in `res.at_bound` with no error (NaN), and the errors of the
others are those of a fit with it fixed at that value. Parameters the data do not separate (two that
trade against each other exactly, or one with no effect on the curve) are listed in `res.degenerate`
with no error; the others keep theirs. A direction counts as unconstrained when its singular value in
the column-normalised Jacobian is under `fit.RCOND` (1e-4) of the largest, and a parameter is degenerate
when such directions give it more variance than the constrained ones. The other parameters' errors
include the unconstrained directions' share, so none is the too-small error of a truncated
pseudo-inverse.

### Many starts and the number of layers

`reflectofit.search` keeps the best of many starts and compares structures by BIC. One fringe
order in thickness is 2 pi / (d q_span) relative, and a start more than half an order off ends an
order away, so `thickness_starts` gives each guess halved and doubled, a fixed grid, and for films
of 200 Å or more starts within 10 % of each guess, every min(2 %, pi / (d q_span)) when you pass
the curve's q range as `q_span`, every 2 % without. `layer_count` fits every candidate from its
starts and keeps the lowest BIC: the fit's own with the `poisson` or `chi2` loss, the Gaussian BIC
of the residuals with `log` or `raw`.

```python
from reflectofit.search import layer_count, thickness_starts

starts = thickness_starts([kiessig_estimate], q_span=curve.q.max() - curve.q.min())
choice = layer_count(
    {"film": [film_model(d) for d in starts], "film/cap": [capped_model(d) for d in starts]},
    curve,
    loss="poisson",
    counts_scale=1e8,
)
print(choice.best, choice.margin(), choice.result.values)
```

`film_model` and `capped_model` are your own functions that return a `Model` for a start
thickness. `margin()` is how much lower the chosen BIC is than the next one: under 2 the data
hardly prefer it, over 10 strongly. On a measured curve the residuals are mostly model error and
correlated, so the BIC overstates the case for an added layer: there a margin over 10 is
necessary, not sufficient.
