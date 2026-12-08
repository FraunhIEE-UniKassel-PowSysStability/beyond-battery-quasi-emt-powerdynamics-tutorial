# RMS vs. Quasi-EMT Modelling with PowerDynamics.jl — Beyond Battery Tutorial

Companion notebook to the talk *PowerDynamics.jl and Quasi-EMT Modelling* (S. Eberlein, Fraunhofer IEE) at the
2nd consortium meeting (2. Konsortialtreffen) of the research project *Beyond Battery*, December 2026.
Software: [PowerDynamics.jl](https://github.com/JuliaEnergy/PowerDynamics.jl).

A modified IEEE 9-bus system (synchronous generator, grid-forming and grid-following inverter) is built with the same
device models in two network formulations: **RMS** (algebraic network, DAE) and **quasi-EMT** (dynamic lines and bus
capacitances in the dq frame, ODE). The comparison isolates the effect of the network dynamics:

| Section | Content |
|---|---|
| 1 | test system, one switch for the network formulation, model size, identical operating point, check against the reference model |
| 2 | load step: electromechanical time scale (agreement) and converter time scale (instability only in quasi-EMT) |
| 3 | eigenvalues of both formulations, participation factors per device |
| 4 | stability limit in grid strength (eigenvalue sweep and bisection) |
| 5 | impedance-based stability analysis: dq impedances of the GFL inverter and of the grid from the linear model, generalized Nyquist criterion |
| 6 | sub- and super-synchronous oscillations: a dq mode at fₘ appears at f₀ ± fₘ in the phase quantities (stability classes after CIGRE CSE 37) |
| 7 | power oscillation damping: electromechanical mode vs. converter modes over grid strength |

Main results: the electromechanical modes (≈ 0.6–0.8 Hz) agree in both formulations. The RMS model misses the
converter modes caused by the network dynamics and predicts the GFM–GFL interaction mode (≈ 27 Hz) as too well damped:
the stability limit in grid strength is at a 47 % higher line impedance in RMS than in quasi-EMT.

The test system is the one from the [PoSyDyS 2026 paper companion](https://github.com/pik-icone/PoSyDysPaperCompanion)
(H. Würfel, PIK), also used in the
[ISGT 2026 small-signal tutorial](https://github.com/FraunhIEE-UniKassel-PowSysStability/isgt2026-powerdynamics-tutorial).

**View the results directly:** open [`ieee9bus_rms_vs_qemt.ipynb`](ieee9bus_rms_vs_qemt.ipynb); GitHub renders the
executed notebook with all outputs and figures.

## Files

| File | Content |
|---|---|
| `ieee9bus_rms_vs_qemt.ipynb` | executed notebook with all outputs and figures |
| `ieee9bus_rms_vs_qemt.jl` | source (Literate.jl format), runs as a plain Julia script |
| `make.jl` | regenerates the notebook (and the SVG figures in `figures/`) |
| `Project.toml`, `Manifest.toml` | pinned environment (Julia 1.12, PowerDynamics 5.0, NetworkDynamics 1.3) |
| `figures/` | the figures as SVG |

## Running

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. ieee9bus_rms_vs_qemt.jl      # run as a script, or
julia --project=. make.jl                      # regenerate the executed notebook and figures/
```

To work with the notebook interactively, install a Julia kernel (`using Pkg; Pkg.add("IJulia")`) and open
`ieee9bus_rms_vs_qemt.ipynb` in Jupyter or VS Code. A full run takes about 5 minutes as a script and about
10 minutes via `make.jl` on a laptop, most of it compilation.

## License

MIT, see [LICENSE](LICENSE).
