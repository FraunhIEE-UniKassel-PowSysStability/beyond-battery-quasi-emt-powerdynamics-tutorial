# Generate the executed Jupyter notebook (and the figures as SVG) from the Literate source.
#
# Run from this folder:  julia --project=. make.jl
#
# Output: ieee9bus_rms_vs_qemt.ipynb (with all outputs and figures embedded) and figures/*.svg

using Literate

const HERE = @__DIR__
ENV["TUTORIAL_FIGDIR"] = joinpath(HERE, "figures")
mkpath(ENV["TUTORIAL_FIGDIR"])

Literate.notebook(joinpath(HERE, "ieee9bus_rms_vs_qemt.jl"), HERE; execute=true, credit=false)
