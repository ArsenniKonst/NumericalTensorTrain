# Reuse the user's loaded TensorTrainModule (original or fixed). In a fresh
# session, load the fixed library once, without replacing an existing module.
if !isdefined(@__MODULE__, :TensorTrainModule)
    include(joinpath(@__DIR__, "tt_cross.jl"))
end

module QTTMConstruction

using Libdl
using ..TensorTrainModule: TensorTrainMatrix

export build_calc_tensors, calc_tensors, qttm_construction

const CPP_DIR = joinpath(@__DIR__, "code")
const DEFAULT_LIBRARY = joinpath(CPP_DIR, "build", "libcalc_tensors." * Libdl.dlext)

"""
    build_calc_tensors(; library_path=DEFAULT_LIBRARY, cxx=get(ENV, "CXX", "g++"), force=false)

Build the C++17 bridge to `code/tensors_build.hpp`. Returns its absolute shared
library path. Rebuilds when the wrapper or any header is newer than the library.
`cxx` is one executable name/path, not a shell command with compiler flags.
"""
function build_calc_tensors(; library_path::AbstractString=DEFAULT_LIBRARY,
                            cxx::AbstractString=get(ENV, "CXX", "g++"), force::Bool=false)
    output = abspath(library_path)
    source = joinpath(CPP_DIR, "calc_tensors_c.cpp")
    dependencies = [source; filter(p -> endswith(p, ".hpp") || endswith(p, ".h"),
                                   readdir(CPP_DIR; join=true))]
    if !force && isfile(output) && all(p -> mtime(p) <= mtime(output), dependencies)
        return output
    end
    mkpath(dirname(output))
    temporary, io = mktemp(dirname(output))
    close(io)
    try
        link_flag = Sys.isapple() ? "-dynamiclib" : "-shared"
        run(Cmd([String(cxx), "-std=c++17", "-O3", "-fPIC", link_flag,
                 source, "-o", temporary]))
        mv(temporary, output; force=true)
    finally
        isfile(temporary) && rm(temporary)
    end
    output
end

"""
    calc_tensors(; l_max=2, n_theta=500, J=1.0, H=0.1, Temp=0.8,
                   integration_eps=1e-6, library_path=DEFAULT_LIBRARY, build=true)

Call the C++ core generators used by `calc_tensors.cpp`, with its default model
parameters. Returns `(first, middle, last, n, layout)`; cores are Float64 vectors
owned by Julia, n=(l_max+1)^2, and layout is `:right_row_left_col`.

Native first-index-fastest shapes are `(n,n,1,n)`, `(n,n,n,n)`, `(1,n,n,n)`.
`build=false` uses an already-built shared library. This calls the upstream
quadrature unchanged; it does not perform TT rounding or certify quadrature error.
"""
function calc_tensors(; l_max::Integer=2, n_theta::Integer=500,
                      J::Real=1.0, H::Real=0.1, Temp::Real=0.8,
                      integration_eps::Real=1e-6,
                      library_path::AbstractString=DEFAULT_LIBRARY, build::Bool=true)

    0 <= l_max <= 10 || throw(ArgumentError("l_max must be in 0:10 (C++ factorial limit)"))
    2 <= n_theta <= typemax(Cint) || throw(ArgumentError("n_theta must be in 2:$(typemax(Cint))"))
    j, h, temp, eps = Float64.((J, H, Temp, integration_eps))
    isfinite(j) && j > 0 && isfinite(temp) && temp > 0 ||
        throw(ArgumentError("J and Temp must be finite and positive"))
    isfinite(h) && isfinite(j/temp) && j/temp > 0 && isfinite(h/temp) ||
        throw(ArgumentError("H and parameter ratios must be finite; J/Temp must be positive"))
    isfinite(eps) && eps > 0 || throw(ArgumentError("integration_eps must be finite and positive"))
    path = build ? build_calc_tensors(; library_path) : abspath(library_path)
    n = (Int(l_max) + 1)^2
    first = Vector{Float64}(undef, n^3)
    middle = Vector{Float64}(undef, n^4)
    last = Vector{Float64}(undef, n^3)
    message = zeros(UInt8, 1024)
    handle = Libdl.dlopen(path)
    try
        function_pointer = Libdl.dlsym(handle, :qttm_calc_cores)
        status = ccall(function_pointer, Cint,
                       (Cint, Cint, Cdouble, Cdouble, Cdouble, Cdouble,
                        Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                        Ptr{Cdouble}, Csize_t, Ptr{UInt8}, Csize_t),
                       l_max, n_theta, j, h, temp, eps,
                       first, length(first), middle, length(middle),
                       last, length(last), message, length(message))
        if status != 0
            stop = something(findfirst(iszero, message), length(message)+1)
            error("C++ core construction failed: " * String(message[1:stop-1]))
        end
    finally
        Libdl.dlclose(handle)
    end
    (; first, middle, last, n, layout=:right_row_left_col)
end

function core_permutation(layout::Symbol)
    layout === :right_row_left_col && return (3, 2, 4, 1)
    layout === :left_row_right_col && return (1, 2, 4, 3)
    throw(ArgumentError("layout must be :right_row_left_col or :left_row_right_col"))
end

"""
    qttm_construction(first, middle, last, d; n, layout=:right_row_left_col)
    qttm_construction(cores::NamedTuple, d)
    qttm_construction(d; kwargs...)

Construct a `TensorTrainMatrix` with `d >= 2` sites: first, d-2 identical middle
cores, last. The first method accepts flat vectors (n can be inferred from the
middle vector's length n^4) or four-dimensional arrays (no n keyword needed).

For flat vectors, all physical dimensions and internal bonds equal n. Arrays
also allow distinct physical dimensions and bond ranks, subject to compatibility.
Default layout matches the actual C++ source: (right bond, row, left bond, column).
Use `:left_row_right_col` for data already supplied in that alternative order.

All constructed sites own independent storage, including repeated middle sites.
The matrix has exponent 0 and is marked nonorthogonal. No SVD, normalization,
rounding, or additional binary quantization is performed.

The NamedTuple form accepts the output of `calc_tensors`. The one-integer form
calls `calc_tensors(; kwargs...)` and constructs the matrix directly.
"""
function qttm_construction(first::AbstractArray{<:Number,4},
                           middle::AbstractArray{<:Number,4},
                           last::AbstractArray{<:Number,4}, d::Integer;
                           layout::Symbol=:right_row_left_col)
    2 <= d < typemax(Int) || throw(ArgumentError("d must be at least 2 and fit in Int"))
    sites = Int(d)
    permutation = core_permutation(layout)
    T = promote_type(eltype(first), eltype(middle), eltype(last))
    canonical = map((first, middle, last)) do source
        all(>(0), size(source)) || throw(ArgumentError("Core dimensions must be positive"))
        all(isfinite, source) || throw(ArgumentError("Core entries must be finite"))
        permutedims(Array{T,4}(source), permutation)
    end
    f, m, l = canonical  # Each now has axes (left, row, column, right).
    all(c -> size(c,2) == size(c,3), canonical) ||
        throw(DimensionMismatch("TensorTrainMatrix requires square physical dimensions at each site"))
    size(f,1) == 1 && size(l,4) == 1 ||
        throw(DimensionMismatch("First left bond and last right bond must be 1; check layout"))
    if sites == 2
        size(f,4) == size(l,1) || throw(DimensionMismatch("Boundary bonds do not match"))
    else
        size(f,4) == size(m,1) && size(m,4) == size(l,1) ||
            throw(DimensionMismatch("Boundary and middle bonds do not match"))
        sites == 3 || size(m,1) == size(m,4) ||
            throw(DimensionMismatch("A repeated middle core must have equal left and right bonds"))
    end
    cores = Vector{Array{T,3}}(undef, sites)
    for k in 1:sites
        source = k == 1 ? f : k == sites ? l : m
        cores[k] = copy(reshape(source, size(source,1), size(source,2)*size(source,3), size(source,4)))
    end
    TensorTrainMatrix(cores, 0, (-1, sites+1))
end

function qttm_construction(first::AbstractVector{<:Number},
                           middle::AbstractVector{<:Number},
                           last::AbstractVector{<:Number}, d::Integer;
                           n::Integer=isqrt(isqrt(length(middle))),
                           layout::Symbol=:right_row_left_col)
    n > 0 && big(n)^4 == length(middle) ||
        throw(DimensionMismatch("Middle vector must have length n^4 for positive n"))
    big(n)^3 == length(first) == length(last) ||
        throw(DimensionMismatch("Boundary vectors must each have length n^3"))
    n = Int(n)
    core_permutation(layout)  # Validate before interpreting the buffers.
    first_shape, last_shape = layout === :right_row_left_col ?
        ((n,n,1,n), (1,n,n,n)) : ((1,n,n,n), (n,n,1,n))
    qttm_construction(reshape(first, first_shape), reshape(middle, n,n,n,n),
                      reshape(last, last_shape), d; layout)
end

function qttm_construction(cores::NamedTuple, d::Integer)
    qttm_construction(cores.first, cores.middle, cores.last, d; n=cores.n, layout=cores.layout)
end

function qttm_construction(d::Integer; kwargs...)
    2 <= d < typemax(Int) || throw(ArgumentError("d must be at least 2 and fit in Int"))
    qttm_construction(calc_tensors(; kwargs...), d)
end

end # module QTTMConstruction

using .QTTMConstruction
