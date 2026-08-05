# ============================================================================ #
# Interpolation Helpers
# ============================================================================ #

struct LogSpline{T, I <: DataInterpolations.AbstractInterpolation{T}} <: DataInterpolations.AbstractInterpolation{T}
    _itp::I
end

function LogSpline(u::AbstractVector, t::AbstractVector; kwargs...)
    all(>(0), u) || throw(ArgumentError("All u values must be positive for LogSpline"))
    all(>(0), t) || throw(ArgumentError("All t values must be positive for LogSpline"))
    itp = PCHIPInterpolation(log.(u), log.(t); kwargs...)
    return LogSpline{eltype(u), typeof(itp)}(itp)
end

(s::LogSpline)(x::Real) = exp(s._itp(log(x)))

function Base.getproperty(s::LogSpline, sym::Symbol)
    if sym === :u
        return exp.(getfield(s, :_itp).u)
    elseif sym === :t
        return exp.(getfield(s, :_itp).t)
    else
        return getfield(s, sym)
    end
end

const _EXTRAPOLATION_STRINGS = Dict(
    ExtrapolationType.None => "None",
    ExtrapolationType.Constant => "Constant",
    ExtrapolationType.Linear => "Linear",
    ExtrapolationType.Extension => "Extension",
    ExtrapolationType.Periodic => "Periodic",
    ExtrapolationType.Reflective => "Reflective",
)
const _EXTRAPOLATION_FROM_STRING = Dict(v => k for (k, v) in _EXTRAPOLATION_STRINGS)

function Base.write(g::Union{HDF5.File, HDF5.Group}, spline::LogSpline)
    itp = getfield(spline, :_itp)
    g["t"] = collect(spline.t)
    g["u"] = collect(spline.u)
    HDF5.attrs(g)["extrapolation_left"] = _EXTRAPOLATION_STRINGS[itp.extrapolation_left]
    HDF5.attrs(g)["extrapolation_right"] = _EXTRAPOLATION_STRINGS[itp.extrapolation_right]
    return nothing
end

function Base.read(g::Union{HDF5.File, HDF5.Group}, ::Type{LogSpline})
    t = HDF5.read(g, "t")
    u = HDF5.read(g, "u")
    extl = _EXTRAPOLATION_FROM_STRING[HDF5.read_attribute(g, "extrapolation_left")]
    extr = _EXTRAPOLATION_FROM_STRING[HDF5.read_attribute(g, "extrapolation_right")]
    return LogSpline(u, t; extrapolation_left = extl, extrapolation_right = extr)
end
