module CosmoCore

using CommonSolve
using HCubature
using DataInterpolations
using HDF5
using Integrals
using SciMLBase
using StatsBase: mad, median
using Reexport

@reexport using SciMLBase

include("CosmoCore/Globals.jl")
export AbstractCorrelation, AbstractDiagram, AbstractModel, CombinedD, D₊_EdS, P13, P13μ,
    P22μ, PowerSpectrum, SPTδδ, SPTδθ, SPTθθ, δδ, δθ, θθ

include("CosmoCore/OneLoopSPT.jl")
export OneLoopBatchProblem, OneLoopIntegration, OneLoopProblem, OneLoopSolution

include("CosmoCore/OneDimProjection.jl")
export OneDimProjBatchProblem, OneDimProjProblem, OneDimProjSolution

# Utility functions: variance, rescaling, domains
include("CosmoCore/Utilities.jl")
export σ2, σ2_d

# Interpolation of batch solutions
include("CosmoCore/Interpolation.jl")
export LogSpline

end # module CosmoCore
