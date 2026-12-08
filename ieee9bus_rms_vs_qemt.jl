# # RMS vs. Quasi-EMT Modelling of a Converter-Dominated Grid with PowerDynamics.jl
#
# Companion notebook to the talk *PowerDynamics.jl and Quasi-EMT Modelling* (S. Eberlein, Fraunhofer IEE) at the
# 2nd consortium meeting (2. Konsortialtreffen) of the research project *Beyond Battery*, December 2026.
# Repository: [beyond-battery-quasi-emt-powerdynamics-tutorial](https://github.com/FraunhIEE-UniKassel-PowSysStability/beyond-battery-quasi-emt-powerdynamics-tutorial).
# Software: [PowerDynamics.jl](https://github.com/JuliaEnergy/PowerDynamics.jl).
#
# **One device library, two network formulations.** A modified IEEE 9-bus system with a synchronous generator (SG), a
# grid-forming (GFM) and a grid-following (GFL) inverter is built twice:
#
# - **RMS**: the network is algebraic (phasor lines and shunts, $\mathbf 0 = \mathbf Y\,\mathbf u - \mathbf i$).
# - **Quasi-EMT**: lines are dynamic RL branches and bus capacitances are dynamic, both in the dq frame rotating at the
#   nominal frequency ($L\,\dot{\mathbf i} = \mathbf u_\text{src} - \mathbf u_\text{dst} - (R + \mathrm j\omega_0 L)\,\mathbf i$).
#
# All device models (SG with stator dynamics, AVR and governor, both inverters with LCL filter and cascaded control) and
# the power flow are **identical**. The comparison therefore isolates the effect of the network dynamics.
#
# **Stability classes by frequency.** The results are read with the classification of M. Lindner et al., *Suitable
# Classification of Power System Stability Phenomena*, CIGRE Science & Engineering (CSE) N°37, June 2025. It classifies
# phenomena by the frequencies of the phase signals (voltages and currents in the stationary abc frame):
#
# | Frequency of the phase signals | Class (CSE 37) | Modelling |
# |---|---|---|
# | $f_0 \pm 3$ Hz | angle, frequency and voltage stability (incl. local and inter-area power oscillations) | phasor (RMS) models adequate |
# | $0 < f < f_0 - 3$ Hz and $f_0 + 3$ Hz $< f < 2 f_0$ | sub-/supersynchronous stability | network resonances up to $2 f_0$ and fast controls needed |
# | $f \geq 2 f_0$ | harmonic stability | impedance-based methods, EMT |
#
# A mode with frequency $f_m$ in the dq frame produces spectral lines at $f_0 \pm f_m$ in the phase signals. Modes with
# $f_m < 3$ Hz therefore belong to the classical classes, modes with $3\ \mathrm{Hz} < f_m < f_0$ to the
# sub-/supersynchronous class.
#
# | Question | Section |
# |---|---|
# | Same operating point, different model size? | 1 |
# | Where do RMS and quasi-EMT agree in the time domain, and where not? | 2 |
# | Which modes does the RMS model miss? Who participates in them? | 3 |
# | How large is the stability margin in each formulation? | 4 |
# | Does an impedance-based analysis (GFL vs. grid) give the same result? | 5 |
# | What does a 28 Hz mode in dq look like in the phase quantities (sub- and super-synchronous)? | 6 |
# | Is RMS sufficient for power oscillation damping (POD) studies? | 7 |
#
# The test system is the one from the [PoSyDyS 2026 paper companion](https://github.com/pik-icone/PoSyDysPaperCompanion)
# (H. Würfel, PIK), also used in the [ISGT 2026 small-signal tutorial](https://github.com/FraunhIEE-UniKassel-PowSysStability/isgt2026-powerdynamics-tutorial).
#
# **Running the notebook:** `julia --project=. -e 'using Pkg; Pkg.instantiate()'` in this folder, then open the
# notebook with a Julia kernel (IJulia) or run the script `ieee9bus_rms_vs_qemt.jl` directly. A full run takes about
# 5–10 minutes on a laptop, most of it compilation.

using PowerDynamics, PowerDynamics.Library        # components, power flow, initialization
using NetworkDynamics                              # network compiler and linear analysis
using ModelingToolkit                              # @named
using PoSyDysPaperCompanion                        # line data, GFL model and reference model of the 9-bus system
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqNonlinearSolve, DiffEqCallbacks  # time domain (ODE and DAE)
using SymbolicIndexingInterface: SymbolicIndexingInterface as SII
using LinearAlgebra, Printf
using CairoMakie
const PSC = PoSyDysPaperCompanion
set_fbase!(60); set_Sbase!(100)                    # IEEE 9-bus: 60 Hz, 100 MVA
nothing #hide

# Plot style and helpers (figures are also exported as SVG if the environment variable `TUTORIAL_FIGDIR` is set).

const BLUE, GREEN, ORANGE, GREY = Makie.RGB(0, 91/255, 127/255), Makie.RGB(23/255, 156/255, 125/255),
                                  Makie.RGB(245/255, 130/255, 32/255), Makie.RGB(120/255, 140/255, 150/255)
const STYLE = Dict(:qemt => (color=BLUE, linestyle=:solid, marker=:circle, label="quasi-EMT"),
                   :rms  => (color=ORANGE, linestyle=:dash, marker=:xcross, label="RMS"))
set_theme!(Theme(fontsize=22, Axis=(xgridstyle=:dash, ygridstyle=:dash), Lines=(linewidth=2.5,)))
const FIGDIR = get(ENV, "TUTORIAL_FIGDIR", "")
exportfig(name, fig) = (isempty(FIGDIR) || save(joinpath(FIGDIR, name * ".svg"), fig); fig)
ζ(λ) = -real(λ) / abs(λ)                           # damping ratio
hz(λ) = λ / 2π                                     # rad/s → Hz
nothing #hide

# ## 1 One test system, two network formulations
#
# Modified IEEE 9-bus system (60 Hz, 100 MVA):
# - **Bus 1:** SG (Sauer–Pai machine with stator dynamics, AVR type I, TGOV1)
# - **Bus 2:** GFM inverter (droop control, LCL filter, cascaded voltage and current control) instead of SG 2
# - **Bus 3:** GFL inverter (PLL, constant-power outer loop, current control) instead of SG 3
# - constant-impedance loads at buses 5, 6, 8; line charging aggregated as bus capacitances
# - grid strength: all line impedances (not the transformers) are scaled by `Zscale` (1 = original data)
#
# The network formulation is a single switch `net ∈ (:rms, :qemt)` that selects the branch and shunt models:
#
# | Element | RMS | Quasi-EMT |
# |---|---|---|
# | lines and transformers | `PiLine` (algebraic) | `DynamicSeriesRLBranch` (2 states each) |
# | bus capacitances (line charging, small terminal capacitances) | `StaticShunt` (algebraic) | `DynamicCShunt` (2 states each) |
# | SG, GFM, GFL, loads | identical | identical |
#
# Both variants use the same power-flow models (π-lines and static shunts), so they share the operating point.

shunt(net, B) = net === :qemt ? DynamicCShunt(; B, name=:shunt) : StaticShunt(; B, G=0, name=:shunt)
static_branch(R, X) = PiLine(; R, X, B_src=0, B_dst=0, G_src=0, G_dst=0, name=:branch)

function branch(net, R, X; src, dst, name)
    net === :rms && return compile_line(MTKLine(static_branch(R, X)); src, dst, name)
    line = compile_line(MTKLine(DynamicSeriesRLBranch(; R, X, name=:branch)); src, dst, name)
    set_pfmodel!(line, compile_line(MTKLine(static_branch(R, X)); src, dst))
    line
end

function machine_bus(net; vidx, pf, machine_p)
    @named machine = SauerPaiMachine(; stator_dynamics=true, vf_input=true, τ_m_input=true, R_s=0.000125,
        T″_d0=0.01, T″_q0=0.01, machine_p...)
    @named avr = AVRTypeI(vr_min=-5, vr_max=5, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=1, Te=0.314,
        E1=3.3, Se1=0.6602, E2=4.5, Se2=4.2662, tmeas_lag=false)
    @named gov = TGOV1(R=0.05, T1=0.05, T2=2.1, T3=7.0, DT=0, V_max=5, V_min=-5)
    generator = CompositeInjector([machine, avr, gov]; name=:generator)
    compile_bus(MTKBus(generator, shunt(net, 1e-5)); vidx, pf, name=Symbol(:bus, vidx))
end

function gfm_bus(net; vidx, pf)
    @named gfm = ComposableInverter.DroopInverter(filter_type=:LCL, droop₊Kp=0.4/(2π*60), droop₊Kq=0.04)
    bus = compile_bus(MTKBus(gfm, shunt(net, 1e-5)); vidx, pf, name=Symbol(:bus, vidx))
    add_initformula!(bus, @initformula :gfm₊droop₊Vset = sqrt(:busbar₊u_r^2 + :busbar₊u_i^2))
    bus
end

gfl_bus(net; vidx, pf) =
    compile_bus(MTKBus(PSC.ConstantPowerInverter(; name=:gfl), shunt(net, 1e-5)); vidx, pf, name=Symbol(:bus, vidx))

function load_bus(net; vidx, P, Q, B)      # load admittance follows from the power flow (P, Q)
    bus = compile_bus(MTKBus(ConstantYLoad(; name=:load), shunt(net, B)); vidx, name=Symbol(:bus, vidx))
    set_pfmodel!(bus, compile_bus(MTKBus(Library.PQConstraint(; P, Q, name=:PQConstraint), StaticShunt(; B, G=0, name=:shunt))))
    bus
end

function junction_bus(net; vidx, B)
    bus = compile_bus(MTKBus(shunt(net, B)); vidx, name=Symbol(:bus, vidx))
    set_pfmodel!(bus, compile_bus(MTKBus(StaticShunt(; B, G=0, name=:shunt))))
    bus
end

function build_ieee9bus(net::Symbol)
    L = PSC.LINEP                                    # line data (R, X, B) of the IEEE 9-bus system
    Bbus = [(sum(L.B[L.src .== i]) + sum(L.B[L.dst .== i])) / 2 for i in 1:9]   # line charging per bus
    gen1p = (; X_ls=0.01460, X_d=0.1460, X′_d=0.0608, X″_d=0.06, X_q=0.1000, X′_q=0.0969, X″_q=0.06,
               T′_d0=8.96, T′_q0=0.310, H=23.64)
    buses = [
        machine_bus(net; vidx=1, pf=pfSlack(V=1.04), machine_p=gen1p),
        gfm_bus(net; vidx=2, pf=pfPV(V=1.025, P=1.63)),
        gfl_bus(net; vidx=3, pf=pfPV(V=1.025, P=0.85)),
        junction_bus(net; vidx=4, B=Bbus[4]),
        load_bus(net; vidx=5, P=-1.25, Q=-0.5, B=Bbus[5]),
        load_bus(net; vidx=6, P=-0.9, Q=-0.3, B=Bbus[6]),
        junction_bus(net; vidx=7, B=Bbus[7]),
        load_bus(net; vidx=8, P=-1.0, Q=-0.35, B=Bbus[8]),
        junction_bus(net; vidx=9, B=Bbus[9]),
    ]
    lines = [branch(net, r.R, r.X; src=r.src, dst=r.dst, name=Symbol(iszero(r.R) ? :t : :l, r.src, :_, r.dst))
             for r in eachrow(L)]
    Network(buses, lines; warn_order=false)
end
nothing #hide

# Changing `Zscale` sets new line impedances in the dynamic model and in its power-flow model, followed by a new power
# flow and initialization of all controller states and set-points (`initialize_from_pf!`). Operating points are cached.

const NW = Dict(net => build_ieee9bus(net) for net in (:rms, :qemt))

function operating_point(net, Z)
    nw = Network(NW[net])                            # copy of the network
    for line in nw.im.edgem
        src, dst = get_graphelement(line)
        r = findfirst((PSC.LINEP.src .== src) .& (PSC.LINEP.dst .== dst))
        R, X = PSC.LINEP.R[r], PSC.LINEP.X[r]
        if !iszero(R)                                # lines are scaled, transformers (R = 0) are not
            R, X = Z * R, Z * X
        end
        for c in (has_pfmodel(line) ? (line, get_pfmodel(line)) : (line,))
            set_default!(c, :branch₊R, R); set_default!(c, :branch₊X, X)
        end
    end
    initialize_from_pf!(nw; tol=1e-7, nwtol=1e-6, verbose=false, warn=false)
end
const OPS = Dict{Tuple{Symbol,Float64},Any}()
op(net, Z) = get!(() -> operating_point(net, Z), OPS, (net, Z))
nothing #hide

# Power flow (identical for both variants):

show_powerflow(NW[:qemt])

# **Model size.** The RMS model is a differential-algebraic system (DAE, mass matrix with zero rows for the bus
# voltages); the quasi-EMT model is an ordinary differential equation (ODE) without algebraic constraints.

for net in (:rms, :qemt)
    M = NW[net].mass_matrix
    ndiff = M isa UniformScaling ? dim(NW[net]) : count(!iszero, diag(M))
    @printf("%-5s %3d variables: %3d differential, %3d algebraic\n", net, dim(NW[net]), ndiff, dim(NW[net]) - ndiff)
end
dev = maximum(abs(op(:rms, 1.0)[VIndex(i, s)] - op(:qemt, 1.0)[VIndex(i, s)]) for i in 1:9, s in (:busbar₊u_r, :busbar₊u_i))
@printf("max. difference of the bus voltages between the two operating points: %.1e pu\n", dev)

# **Check:** the quasi-EMT variant reproduces the reference model of the paper companion (`load_ieee9bus_emt`), which
# is used in the ISGT tutorial. `linearize_network` differentiates the network right-hand side with ForwardDiff
# (exact Jacobian), `reduce_dae` eliminates the algebraic variables (Schur complement).

Aₛ(s) = reduce_dae(linearize_network(s)).A
let (_, s_ref) = load_ieee9bus_emt(gfm=true, gfl=true, verbose=false)
    λ, λref = eigvals(Aₛ(op(:qemt, 1.0))), eigvals(Aₛ(s_ref))
    @printf("%d eigenvalues each, max. distance to the reference: %.1e 1/s\n", length(λ),
        maximum(minimum(abs.(λref .- l)) for l in λ))
end

# ## 2 Time domain: load step
#
# 10 % load increase (admittance) at bus 8 at t = 0. The same event, solver (Rodas5P, a stiff Rosenbrock method for ODEs
# and DAEs with mass matrix) and tolerances are used for both variants.

function load_step_problem(s; tspan=(-0.05, 0.6), ΔG=1.1)
    affect! = integrator -> begin
        st = NWState(integrator)
        st[VIndex(8, :load₊G)] *= ΔG
        save_parameters!(integrator)
    end
    ODEProblem(extract_nw(s), s, tspan; add_nw_cb=PresetTimeCallback(0.0, affect!))
end
simulate(net, Z; kw...) = solve(load_step_problem(op(net, Z); kw...), Rodas5P(); reltol=1e-6, abstol=1e-8)
nothing #hide

# ### Electromechanical time scale (seconds)
#
# SG speed and GFM active power over 15 s at nominal grid strength: both formulations give the same response. The
# electromechanical oscillation (≈ 0.8 Hz) and the frequency response are governed by the SG inertia, the governor and
# the GFM droop, which are far slower than the network dynamics.

em_sols = Dict(net => simulate(net, 1.0; tspan=(-0.5, 15.0)) for net in (:rms, :qemt))
let fig = Figure(size=(1200, 360))
    ts = range(-0.5, 15; length=3000)
    ax1 = Axis(fig[1, 1]; xlabel="time [s]", ylabel="Δf SG [mHz]", title="SG speed (bus 1)")
    ax2 = Axis(fig[1, 2]; xlabel="time [s]", ylabel="P [pu]", title="GFM active power (bus 2)")
    for net in (:qemt, :rms)
        st = STYLE[net]; sol = em_sols[net]
        lines!(ax1, ts, 1e3 .* 60 .* (sol(ts; idxs=VIndex(1, :generator₊machine₊ω)).u .- 1); st.color, st.linestyle, st.label)
        lines!(ax2, ts, sol(ts; idxs=VIndex(2, :gfm₊droop₊Pmeas)).u; st.color, st.linestyle, st.label)
    end
    axislegend(ax1; position=:rt, framevisible=false)
    exportfig("td_electromechanical", fig)
end

# ### Converter time scale (milliseconds)
#
# Bus voltages in the first 0.6 s at three grid strengths. At `Zscale` = 2.4 the quasi-EMT model shows a growing
# oscillation of about 27 Hz, the RMS model a damped response.

td_cases = [1.0, 2.0, 2.4]
td_sols = Dict((net, Z) => simulate(net, Z) for net in (:rms, :qemt), Z in td_cases)
let fig = Figure(size=(1200, 360))
    ts = range(-0.02, 0.6; length=3000)
    for (k, Z) in enumerate(td_cases)
        ax = Axis(fig[1, k]; title="Zscale = $Z", xlabel="time [s]", ylabel=k == 1 ? "|u| bus 3 (GFL) [pu]" : "")
        for net in (:qemt, :rms)
            st = STYLE[net]
            lines!(ax, ts, td_sols[(net, Z)](ts; idxs=VIndex(3, :busbar₊u_mag)).u; st.color, st.linestyle, st.label)
        end
        ylims!(ax, 0.96, 1.04)
        k == 1 && axislegend(ax; position=:rb, framevisible=false)
    end
    exportfig("td_converter", fig)
end

# ## 3 Modal analysis
#
# Eigenvalues at nominal grid strength. The electromechanical modes (left) coincide; in the converter range (right)
# the quasi-EMT model has additional modes from the line and capacitance dynamics, and the modes present in both
# formulations are shifted. Each mode is labelled with its CSE 37 class, from the spectral lines $f_0 \pm f_m$ it
# produces in the phase signals: all modes that agree lie in the power-frequency range $f_0 \pm 3$ Hz, all modes that
# differ are sub-/supersynchronous or harmonic.

const F0 = 60.0                                    # nominal frequency of the test system
cse37_class(fm) = fm < 3 ? "f₀ ± 3 Hz" : fm < F0 ? "sub-/supersynchronous" : "harmonic"
λs = Dict(net => eigvals(Aₛ(op(net, 1.0))) for net in (:rms, :qemt))
println("Oscillatory modes up to 150 Hz at Zscale = 1 (fₘ: frequency in dq; phase signals at f₀ ± fₘ):")
println("      RMS                         quasi-EMT                     class (CSE 37)")
let modes = Dict(net => sort(filter(λ -> 0.05 < imag(hz(λ)) < 150, λs[net]); by=imag) for net in (:rms, :qemt))
    for k in 1:maximum(length, values(modes))
        cell(net) = k <= length(modes[net]) ? @sprintf("%7.2f Hz  ζ = %5.1f %%", imag(hz(modes[net][k])), 100ζ(modes[net][k])) : " "^22
        println("  ", cell(:rms), "       ", cell(:qemt), "       ", cse37_class(imag(hz(modes[:qemt][k]))))
    end
end

let fig = Figure(size=(1200, 460))
    ax1 = Axis(fig[1, 1]; xlabel="real part [Hz]", ylabel="imaginary part [Hz]", title="Electromechanical range")
    ax2 = Axis(fig[1, 2]; xlabel="real part [Hz]", title="Converter range")
    for (ax, xl, yl) in ((ax1, (-1.0, 0.05), (0, 1.5)), (ax2, (-32, 3), (0, 120)))
        for net in (:qemt, :rms)
            st = STYLE[net]
            sel = filter(λ -> xl[1] < real(hz(λ)) < xl[2] && yl[1] < imag(hz(λ)) < yl[2], λs[net])
            scatter!(ax, real.(hz.(sel)), imag.(hz.(sel)); st.color, st.marker, markersize=net === :qemt ? 14 : 12, st.label)
        end
        vlines!(ax, 0; color=:black, linewidth=1)
        xlims!(ax, xl...); ylims!(ax, yl...)
    end
    for z in (0.05, 0.10)                                   # constant damping-ratio lines
        lines!(ax2, [0, -z / sqrt(1 - z^2) * 120], [0, 120]; color=GREY, linestyle=:dot, linewidth=1.5)
        text!(ax2, -z / sqrt(1 - z^2) * 105, 105; text="ζ = $(round(Int, 100z)) %", color=GREY, fontsize=17, align=(:right, :center))
    end
    hlines!(ax2, F0; color=GREY, linestyle=:dash, linewidth=1.5)  # CSE 37 class boundary: f₀ + fₘ = 2 f₀
    text!(ax2, -31, F0 + 2; text="harmonic", color=GREY, fontsize=17, align=(:left, :bottom))
    text!(ax2, -31, F0 - 2; text="sub-/supersynchronous", color=GREY, fontsize=17, align=(:left, :top))
    axislegend(ax1; position=:lt, framevisible=false)
    exportfig("eigenvalues", fig)
end

# ### Participation factors per device
#
# Participation factors per state carry the symbolic state names; summing them per component gives the participation
# of each device. Two modes are compared at `Zscale` = 2.25, close to the quasi-EMT stability limit:
#
# - the **electromechanical mode** (≈ 0.6 Hz): SG against GFM in both formulations, with identical participation;
# - the **critical converter mode** of the quasi-EMT model (≈ 28 Hz), and the corresponding RMS mode (closest
#   eigenvalue): in quasi-EMT the lines participate, and the GFL inverter dominates.

const GROUPS = ["SG (bus 1)", "GFM (bus 2)", "GFL (bus 3)", "loads & shunts", "lines & trafos"]
function participation_by_device(s, λt)
    pf = participation_factors(s)
    i = argmin(abs.(pf.eigenvalues .- λt))
    agg = zeros(length(GROUPS))
    for (k, sym) in enumerate(pf.sym)
        g = sym isa VIndex ? min(sym.compidx, 4) : 5
        agg[g] += pf.pfactors[k, i]
    end
    pf.eigenvalues[i], agg
end
em_mode(λs) = argmin(λ -> (0.3 < imag(hz(λ)) < 1.5 && ζ(λ) < 0.3) ? ζ(λ) : Inf, λs)   # least-damped, 0.3–1.5 Hz
crit_mode(λs) = argmax(λ -> 5 < imag(hz(λ)) < 150 ? real(λ) : -Inf, λs)                # largest real part, 5–150 Hz

const Z_NEAR = 2.25
λ_near = Dict(net => eigvals(Aₛ(op(net, Z_NEAR))) for net in (:rms, :qemt))
λ_c = crit_mode(λ_near[:qemt])
λ_c_rms = λ_near[:rms][argmin(abs.(λ_near[:rms] .- λ_c))]
pfs = Dict(
    (:qemt, :em) => participation_by_device(op(:qemt, Z_NEAR), em_mode(λ_near[:qemt])),
    (:rms, :em) => participation_by_device(op(:rms, Z_NEAR), em_mode(λ_near[:rms])),
    (:qemt, :conv) => participation_by_device(op(:qemt, Z_NEAR), λ_c),
    (:rms, :conv) => participation_by_device(op(:rms, Z_NEAR), λ_c_rms))
for ((net, m), (λ, agg)) in sort(collect(pfs); by=first)
    @printf("%-5s %-4s %6.2f Hz, ζ = %5.1f %%:  %s\n", net, m, imag(hz(λ)), 100ζ(λ),
        join([@sprintf("%s %.2f", g, a) for (g, a) in zip(GROUPS, agg)], ", "))
end

# State-level participation of the critical quasi-EMT mode:

show_participation_factors(op(:qemt, Z_NEAR); modes=λ -> abs(λ - λ_c) < 1e-6, threshold=0.04)

let fig = Figure(size=(1200, 440))
    for (col, (m, title)) in enumerate(((:em, "Electromechanical mode"), (:conv, "Critical converter mode")))
        ax = Axis(fig[1, col]; xticks=(1:5, GROUPS), xticklabelrotation=π/7, title,
            ylabel=col == 1 ? "participation (sum = 1)" : "")
        barplot!(ax, vcat(1:5, 1:5), vcat(pfs[(:rms, m)][2], pfs[(:qemt, m)][2]); dodge=vcat(fill(1, 5), fill(2, 5)),
            color=vcat(fill(ORANGE, 5), fill(BLUE, 5)))
        ylims!(ax, 0, 1)
        labels = [@sprintf("%s (%.2f Hz, ζ = %.1f %%)", STYLE[net].label, imag(hz(pfs[(net, m)][1])), 100ζ(pfs[(net, m)][1]))
                  for net in (:rms, :qemt)]
        axislegend(ax, [PolyElement(color=ORANGE), PolyElement(color=BLUE)], labels; position=:rt, framevisible=false, labelsize=18)
    end
    Label(fig[0, :], "Zscale = $Z_NEAR"; fontsize=22)
    exportfig("participation", fig)
end

# ## 4 Stability margin: grid strength
#
# Eigenvalues over `Zscale` (new power flow and initialization per value). The quasi-EMT model loses stability by a
# converter mode of about 27 Hz; the RMS model predicts a much larger margin. The limits are found by bisection on the
# largest real part of the converter modes (5–150 Hz). Beyond `Zscale` ≈ 4 the power flow has no solution.

Zs = 1.0:0.05:3.5
sweep = Dict(net => [eigvals(Aₛ(op(net, Z))) for Z in Zs] for net in (:rms, :qemt))
function stability_limit(net; lo=1.0, hi=4.0)
    σmax(Z) = real(crit_mode(eigvals(Aₛ(operating_point(net, Z)))))
    for _ in 1:20
        m = (lo + hi) / 2
        σmax(m) < 0 ? (lo = m) : (hi = m)
    end
    (lo + hi) / 2
end
Zlim = Dict(net => stability_limit(net) for net in (:rms, :qemt))
@printf("stability limit: Zscale = %.3f (quasi-EMT), %.3f (RMS): RMS predicts the limit at %.0f %% higher line impedances\n",
    Zlim[:qemt], Zlim[:rms], 100 * (Zlim[:rms] / Zlim[:qemt] - 1))
for net in (:qemt, :rms)
    λ = crit_mode(eigvals(Aₛ(op(net, round(Zlim[net]; digits=3)))))
    @printf("%-9s critical mode at the limit: %.2f Hz\n", STYLE[net].label, imag(hz(λ)))
end

let fig = Figure(size=(1200, 460))
    for (col, net) in enumerate((:rms, :qemt))
        ax = Axis(fig[1, col]; xlabel="real part [Hz]", ylabel=col == 1 ? "imaginary part [Hz]" : "",
            title="$(STYLE[net].label) eigenvalues")
        for (Z, λz) in zip(Zs, sweep[net])
            sel = filter(λ -> -32 < real(hz(λ)) < 6 && 0 < imag(hz(λ)) < 120, λz)
            scatter!(ax, real.(hz.(sel)), imag.(hz.(sel)); color=fill(Z, length(sel)), colormap=:viridis,
                colorrange=extrema(Zs), markersize=7)
        end
        vlines!(ax, 0; color=:black, linewidth=1)
        xlims!(ax, -32, 6); ylims!(ax, 0, 120)
    end
    Colorbar(fig[1, 3]; colormap=:viridis, limits=extrema(Zs), label="Zscale")
    ax = Axis(fig[1, 4]; xlabel="Zscale", ylabel="largest real part [1/s]", title="Modes 5–150 Hz")
    for net in (:qemt, :rms)
        st = STYLE[net]
        lines!(ax, Zs, [real(crit_mode(λz)) for λz in sweep[net]]; st.color, st.linestyle, st.label)
        vlines!(ax, Zlim[net]; color=st.color, linestyle=:dot, linewidth=1.5)
    end
    hlines!(ax, 0; color=:black, linewidth=1)
    axislegend(ax; position=:lt, framevisible=false)
    colsize!(fig.layout, 4, Relative(0.3))
    exportfig("stability_boundary", fig)
end

# ## 5 Impedance-based stability analysis
#
# The same question from the impedance point of view, as used for converter interactions and harmonic stability: the
# system is split at bus 3 into the **GFL inverter** (with its small terminal capacitance) and the **grid** seen from
# its terminal (trafo 3–9, lines, loads, SG and GFM). Both are 2×2 transfer matrices in the dq frame. They are obtained
# from the linear model, without any injection in a time-domain simulation: `linearize_network` with a perturbation
# `in` of the voltage that enters the trafo edge at bus 3 and the observations `out` of the trafo current $\underline i$
# and the bus voltage $\underline u$ gives $T_i = \underline i/\delta \underline u$ and $T_u = \underline u/\delta \underline u$.
# With $\underline i = G\,(\underline u + \delta\underline u)$ for the grid and $\underline u = Z_v\,\underline i$ for bus 3:
#
# $$Z_\mathrm{grid} = -G^{-1}, \quad G = T_i\,(T_u + I)^{-1}, \qquad Y_\mathrm{GFL} = Z_v^{-1}, \quad Z_v = T_u\,T_i^{-1}.$$
#
# The closed-loop poles are the zeros of $\det(I + Z_\mathrm{grid}\,Y_\mathrm{GFL})$. By the generalized Nyquist criterion,
# the distance of the eigenloci of the return ratio $L(\mathrm j\omega) = Z_\mathrm{grid} Y_\mathrm{GFL}$ to $-1$ is a stability
# margin: it becomes zero when a closed-loop pole crosses the imaginary axis.

const T_SEQ = [1 1im; 1 -1im]                      # dq → complex vector (positive/negative sequence) transformation
pos_seq(M) = (T_SEQ * M / T_SEQ)[1, 1]             # positive-sequence element of a 2×2 dq transfer matrix
function grid_and_gfl(s)                           # s: operating point; returns s ↦ (Zgrid, Ygfl)
    sys = linearize_network(s; in=[EIndex(:t3_9, :src₊u_r), EIndex(:t3_9, :src₊u_i)],
        out=[EIndex(:t3_9, :src₊i_r), EIndex(:t3_9, :src₊i_i), VIndex(3, :busbar₊u_r), VIndex(3, :busbar₊u_i)])
    function (p)
        H = sys(p)
        Ti, Tu = H[1:2, :], H[3:4, :]
        (Zgrid = -inv(Ti / (Tu + I)), Ygfl = inv(Tu / Ti))
    end
end
nyquist_distance(tf, f) = (r = tf(2π * im * f); minimum(abs, 1 .+ eigvals(r.Zgrid * r.Ygfl)))
nothing #hide

# Check: the split reproduces the closed-loop eigenvalues (the determinant vanishes at the critical eigenvalue).

for net in (:qemt, :rms)
    λ = crit_mode(eigvals(Aₛ(op(net, Z_NEAR))))
    r = grid_and_gfl(op(net, Z_NEAR))(λ)
    @printf("%-9s |det(I + Zgrid Ygfl)| at λ = %.2f %+.2fj Hz: %.1e\n", STYLE[net].label,
        real(hz(λ)), imag(hz(λ)), abs(det(I + r.Zgrid * r.Ygfl)))
end

# Positive-sequence grid impedance and Nyquist distance at `Zscale` = 2.25, and the minimum Nyquist distance over
# `Zscale`. At 0 Hz in dq (i.e. at $f_0$ in the phase quantities) RMS and quasi-EMT give the same grid impedance: this is
# where the RMS model is exact. Away from it, the line inductances act with $(s + \mathrm j\omega_0)L$ in quasi-EMT, so
# the grid impedance is higher for supersynchronous (positive dq frequencies) and lower for subsynchronous components.
# The RMS model assumes the impedances at $f_0$ and misses this. The minimum Nyquist distance vanishes at the same
# grid strengths as the eigenvalue analysis (dotted lines).

fdq = -99.75:0.5:99.75                              # dq frequencies (avoid 0 Hz: zero eigenvalue of the angle reference)
fpos = 1:0.25:150
tf_near = Dict(net => grid_and_gfl(op(net, Z_NEAR)) for net in (:rms, :qemt))
dmin = Dict(net => [minimum(f -> nyquist_distance(grid_and_gfl(op(net, Z)), f), fpos) for Z in Zs] for net in (:rms, :qemt))
for net in (:qemt, :rms)
    @printf("%-9s minimum Nyquist distance at Zscale = %.2f (eigenvalue limit: %.3f)\n",
        STYLE[net].label, Zs[argmin(dmin[net])], Zlim[net])
end

let fig = Figure(size=(1200, 450))
    ax1 = Axis(fig[1, 1]; xlabel="frequency in dq [Hz]", ylabel="|Z₊| [pu]", yscale=log10,
        yticks=([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"]), title="Impedance (Zscale = $Z_NEAR)")
    ax2 = Axis(fig[1, 2]; xlabel="frequency in dq [Hz]", ylabel="distance to −1", title="Nyquist distance (Zscale = $Z_NEAR)")
    ax3 = Axis(fig[1, 3]; xlabel="Zscale", ylabel="distance to −1", title="Minimum over frequency")
    lines!(ax1, fdq, [abs(pos_seq(inv(tf_near[:qemt](2π * im * f).Ygfl))) for f in fdq]; color=GREY, label="GFL inverter")
    for net in (:qemt, :rms)
        st = STYLE[net]
        lines!(ax1, fdq, [abs(pos_seq(tf_near[net](2π * im * f).Zgrid)) for f in fdq]; st.color, st.linestyle,
            label="grid / L, " * st.label)
        lines!(ax2, fpos, [nyquist_distance(tf_near[net], f) for f in fpos]; st.color, st.linestyle)
        lines!(ax3, Zs, dmin[net]; st.color, st.linestyle)
        vlines!(ax3, Zlim[net]; color=st.color, linestyle=:dot, linewidth=1.5)
    end
    ylims!(ax1, 0.02, 5); ylims!(ax2, 0, nothing); ylims!(ax3, 0, nothing)
    Legend(fig[2, 1:3], ax1; orientation=:horizontal, framevisible=false)
    exportfig("impedance", fig)
end

# ## 6 Sub- and super-synchronous oscillations
#
# The network quantities are space vectors in a dq frame rotating at the nominal frequency $f_0$ = 60 Hz. A mode at
# $f_m$ in dq appears in the phase quantities at $f_0 - f_m$ (sub-synchronous) and $f_0 + f_m$ (super-synchronous):
# with $\underline x(t) = x_r + \mathrm j x_i$, the phase-a quantity is $x_a(t) = \mathrm{Re}\{\underline x(t)\, e^{\mathrm j 2\pi f_0 t}\}$.
# Two spectral lines, one below $f_0 - 3$ Hz and one between $f_0 + 3$ Hz and $2 f_0$, are the signature of a
# sub-/supersynchronous oscillation (S²SO) in the sense of CSE 37. An RMS model cannot represent it, because it assumes
# the network impedances at $f_0$ for all signals.
#
# Current injected at bus 3 (GFL) after the load step at `Zscale` = 2.25 (critical mode with ζ ≈ 0.3 %), spectrum over
# 0.25–2 s with a Blackman–Harris window (low leakage, so that small components remain visible on a log scale).

spec_sols = Dict(net => simulate(net, Z_NEAR; tspan=(-0.05, 2.0)) for net in (:rms, :qemt))
function spectra(sol; f0=60, window=(0.25, 2.0), dt=1e-4)
    ts = range(window...; step=dt)
    x = sol(ts; idxs=VIndex(3, :busbar₊i_r)).u .+ im .* sol(ts; idxs=VIndex(3, :busbar₊i_i)).u
    xa = real.(x .* cis.(2π * f0 .* ts))                      # phase a
    n = 2π .* (0:length(ts)-1) ./ (length(ts) - 1)
    w = 0.35875 .- 0.48829 .* cos.(n) .+ 0.14128 .* cos.(2n) .- 0.01168 .* cos.(3n)
    dft(sig, f) = abs(sum(w .* sig .* cis.(-2π * f .* ts))) / sum(w)
    xm = sum(w .* x) / sum(w)                                  # remove the operating point (dq: DC component)
    fdq, fabc = -100:0.1:100, 0:0.1:150
    (; fdq, fabc, Sdq=[dft(x .- xm, f) for f in fdq],         # complex signal: amplitude of each e^{j2πft}
       Sabc=[2dft(xa, f) for f in fabc])                       # real signal: single-sided amplitude
end
spec = Dict(net => spectra(spec_sols[net]) for net in (:rms, :qemt))
let S = spec[:qemt]
    fm = S.fdq[argmax(S.Sdq .* (S.fdq .> 5))]
    sub = S.fabc[argmax(S.Sabc .* (5 .< S.fabc .< 55))]; sup = S.fabc[argmax(S.Sabc .* (65 .< S.fabc .< 145))]
    @printf("quasi-EMT: dq peak at %.1f Hz → phase quantities at %.1f Hz (sub-) and %.1f Hz (super-synchronous)\n", fm, sub, sup)
end

let fig = Figure(size=(1200, 400))
    logticks = ([1e-4, 1e-2, 1], ["10⁻⁴", "10⁻²", "1"])
    ax1 = Axis(fig[1, 1]; xlabel="frequency [Hz]", ylabel="amplitude [pu]", yscale=log10, yticks=logticks, title="dq frame (space vector)")
    ax2 = Axis(fig[1, 2]; xlabel="frequency [Hz]", yscale=log10, yticks=logticks, title="phase a")
    for net in (:qemt, :rms)                                    # RMS on top: it would be hidden otherwise
        st = STYLE[net]
        lines!(ax1, spec[net].fdq, max.(spec[net].Sdq, 1e-9); st.color, st.linestyle, linewidth=2, st.label)
        lines!(ax2, spec[net].fabc, max.(spec[net].Sabc, 1e-9); st.color, st.linestyle, linewidth=2, st.label)
    end
    for (ax, fs) in ((ax1, (-28, 28)), (ax2, (32, 60, 88)))
        vlines!(ax, collect(fs); color=GREY, linestyle=:dot, linewidth=1.5)
        ylims!(ax, 1e-5, 2)
    end
    text!(ax1, [-28, 28], [0.4, 0.4]; text=["−fₘ ", " +fₘ"], align=[(:right, :bottom), (:left, :bottom)], color=GREY, fontsize=18)
    text!(ax2, [32, 88], [0.4, 0.4]; text=["f₀ − fₘ ", " f₀ + fₘ"], align=[(:right, :bottom), (:left, :bottom)], color=GREY, fontsize=18)
    axislegend(ax2; position=:rt, framevisible=false)
    exportfig("spectrum", fig)
end

# ## 7 Power oscillation damping: is RMS sufficient?
#
# Damping of the electromechanical mode (SG against GFM) and of the least-damped converter mode over `Zscale`. The
# electromechanical mode is reproduced by the RMS model over the whole range; its damping decreases as the grid weakens,
# which is the classical case for a POD controller (e.g. at the GFM inverter). The converter modes are not: the RMS
# model is optimistic at every grid strength, so the design or tuning of controllers that act through fast inverter
# loops (including POD controllers, whose side effects on the converter modes must be checked) needs the quasi-EMT model.

let fig = Figure(size=(1200, 380))
    ax1 = Axis(fig[1, 1]; xlabel="Zscale", ylabel="damping ratio [%]", title="Electromechanical mode (≈ 0.5–0.8 Hz)")
    ax2 = Axis(fig[1, 2]; xlabel="Zscale", title="Least-damped converter mode (5–150 Hz)")
    for net in (:qemt, :rms)
        st = STYLE[net]
        lines!(ax1, Zs, [100ζ(em_mode(λz)) for λz in sweep[net]]; st.color, st.linestyle, st.label)
        lines!(ax2, Zs, [100 * minimum(ζ, filter(λ -> 5 < imag(hz(λ)) < 150, λz)) for λz in sweep[net]]; st.color, st.linestyle, st.label)
    end
    hlines!(ax2, 0; color=:black, linewidth=1)
    ylims!(ax1, 0, 15)
    axislegend(ax1; position=:rt, framevisible=false)
    exportfig("damping_over_zscale", fig)
end

# ## Summary
#
# - The same device models run in an RMS (DAE) and a quasi-EMT (ODE) network; only the branch and shunt models change.
#   Power flow, initialization, simulation and linearization work the same way for both.
# - **Electromechanical time scale:** RMS and quasi-EMT agree (time domain, eigenvalues, participation). RMS models
#   are adequate for classical power oscillation damping studies in this system, in line with CSE 37 (phasor models in
#   the range $f_0 \pm 3$ Hz).
# - **Converter time scale:** the RMS model misses the modes of the network dynamics, and the GFM–GFL interaction mode
#   (≈ 27 Hz, with participation of the lines) is predicted too well damped. The stability limit in grid strength is
#   overestimated considerably (`Zscale` ≈ 3.3 instead of ≈ 2.3).
# - **Impedance-based analysis:** the dq impedances of the GFL inverter and of the grid follow from the linear model
#   without injection. The RMS grid impedance is exact only at $f_0$; the Nyquist criterion reproduces the stability
#   limits of the eigenvalue analysis in both formulations.
# - A 27–28 Hz mode in the dq frame is a pair of **sub- and super-synchronous** components (≈ 32 Hz and ≈ 88 Hz) in the
#   phase quantities, i.e. a sub-/supersynchronous oscillation in the sense of CSE 37.
# - Quasi-EMT keeps a constant operating point, so all small-signal tools (eigenvalues, participation factors,
#   sensitivities, impedances) remain available — which is not the case for full EMT models in the abc frame.
