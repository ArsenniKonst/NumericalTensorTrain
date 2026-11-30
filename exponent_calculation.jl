# FIX: Reuse modules so including this file does not redefine existing TT types.
isdefined(@__MODULE__, :AMEnModule) || include("amen.jl")
isdefined(@__MODULE__, :HModule) || include("exponent_ttm.jl")

using SparseGridsKit: CCPoints # FIX: Correct package name and import the rule explicitly.
using LinearAlgebra: dot
using .AMEnModule: AMEn!
using .HModule: construct_hamiltonian, construct_single
using .TensorTrainModule: TensorTrain, TensorTrainMatrix, eye # FIX: Import the matrix type too.

function calculate_points(H::TensorTrainMatrix{T}, b::TensorTrain{T},
                          grid::Vector{ComplexF64}; epsilon=1e-8,
                          kappa::Float64=1.0, verbose::Bool=false) where T <: Number

    T <: Complex || throw(ArgumentError("use complex TT cores for contour integration"))
    identity = eye(b.n; T=T) 
    rhs = deepcopy(b) 
    return [first(AMEn!(T(z) * deepcopy(identity) - H, rhs; epsilon=epsilon, rk=5,
                         is_posdef=(imag(z) == 0.0), kappa=kappa, verbose=verbose)) for z in grid]
end

# FIX: Share the contour construction between initialization and refinement.
function contour_rule(quadn::Tuple{Int,Int}, shft::Tuple{Float64,Float64})
    nv, nh = quadn
    a, beta = shft
    v, wv = CCPoints()(nv)
    h, wh = CCPoints()(nh)
    # FIX: Enforce ascending parameters, including the library's special n=2 case.
    if v[1] > v[end]
        reverse!(v); reverse!(wv)
    end
    if h[1] > h[end]
        reverse!(h); reverse!(wh)
    end
    wv .*= 2; wh .*= 2 # FIX: CCPoints weights integrate a probability measure.

    # FIX: The left/up/right/down traversal is clockwise; negate dz to integrate CCW.
    nodes = (-a .+ im*beta .* v, a .* h .+ im*beta,
             a .- im*beta .* v, -a .* h .- im*beta)
    weights = (-im*beta .* wv, -a .* wh, im*beta .* wv, a .* wh)
    grid = vcat(nodes[1], nodes[2][2:end], nodes[3][2:end], nodes[4][2:end-1])
    wght = vcat(weights[1], weights[2][2:end], weights[3][2:end], weights[4][2:end-1])
    # FIX: Solve each corner once, but retain its contributions from BOTH adjacent edges.
    wght[1] += weights[4][end]
    wght[nv] += weights[2][1]
    wght[nv+nh-1] += weights[3][1]
    wght[2nv+nh-2] += weights[4][1]
    return grid, wght
end

# FIX: Centralize the indexing of the four edge blocks, with corners stored once.
function contour_blocks(quadn::Tuple{Int,Int})
    nv, nh = quadn
    return (1:nv, nv+1:nv+nh-1, nv+nh:2nv+nh-2, 2nv+nh-1:2nv+2nh-4)
end

mutable struct Quadrature{T <: Number}
    A       ::TensorTrainMatrix{T}
    H       ::TensorTrainMatrix{T}
    b       ::TensorTrain{T}
    t       ::Vector{Float64}
    epsilon ::Float64
    quadn   ::Tuple{Int,Int}
    shft    ::Tuple{Float64,Float64}
    kappa   ::Tuple{Float64,Float64}
    vls     ::Vector{TensorTrain{T}}
    wght    ::Vector{ComplexF64} # FIX: Contour weights include the complex differential dz.
    grid    ::Vector{ComplexF64}
    verbose ::Bool

    function Quadrature(A::TensorTrainMatrix{T}, H::TensorTrainMatrix{T},
                        b::TensorTrain{T}, t::Vector{Float64},
                        kappa::Tuple{Float64,Float64}, shft::Tuple{Float64,Float64},
                        quadn::Tuple{Int,Int}, epsilon::Float64;
                        verbose=false) where T <: Number
        grid, wght = contour_rule(quadn, shft) # FIX: quadn0 was undefined; grid must be complex.
        vls = TensorTrain{T}[]
        for (side, indices) in enumerate(contour_blocks(quadn))
            # FIX: Append on every edge; the right-edge assignment used to discard old solves.
            isempty(indices) && continue
            append!(vls, calculate_points(H, b, grid[indices]; epsilon=epsilon,
                    kappa=kappa[isodd(side) ? 1 : 2], verbose=verbose))
        end
        new{T}(A, H, b, copy(t), epsilon, quadn, shft, kappa, vls, wght, grid, verbose)
    end
end

function update!(F::Quadrature{T}, newsum::Vector{T}) where T <: Number
    new_quadn = (2*F.quadn[1] - 1, 2*F.quadn[2] - 1)
    grid, wght = contour_rule(new_quadn, F.shft)
    vls = Vector{TensorTrain{T}}(undef, length(grid))
    old_blocks, new_blocks = contour_blocks(F.quadn), contour_blocks(new_quadn)
    for side in 1:4
        # FIX: Only the left block contains its first endpoint; other blocks omit it.
        retained = new_blocks[side][(side == 1 ? 1 : 2):2:end]
        inserted = new_blocks[side][(side == 1 ? 2 : 1):2:end]
        vls[retained] = F.vls[old_blocks[side]]
        grid[retained] = F.grid[old_blocks[side]] # FIX: Preserve old coordinates exactly.
        if !isempty(inserted)
            vls[inserted] = calculate_points(F.H, F.b, grid[inserted]; epsilon=F.epsilon,
                                             kappa=F.kappa[isodd(side) ? 1 : 2], verbose=F.verbose)
        end
    end
    # FIX: Commit only after all new solves succeed, keeping the old cache on failure.
    F.quadn, F.grid, F.wght, F.vls = new_quadn, grid, wght, vls
    display(F.quadn)
    return F(newsum)
end

#= Original evaluator retained for comparison. It can overflow before cancellation.
function (F::Quadrature{T})(res::Vector{T}) where T <: Number
    length(res) == length(F.t) || throw(DimensionMismatch("one result is required per time"))
    fill!(res, zero(T))
    c = [F.wght[i]/(2pi*im) * exp(-im*t*F.grid[i]) for i in eachindex(F.grid), t in F.t]
    for j in eachindex(F.vls)
        Av = F.A * F.vls[j] # FIX: Apply A once per node, outside the inner loop.
        for i in eachindex(F.vls)
            gram = dot(Av, F.vls[i])
            for k in eachindex(F.t)
                res[k] += conj(c[i,k])*c[j,k]*gram # FIX: Evaluate psi(t)'*A*psi(t).
            end
        end
    end
    return res
end
=#

# FIX: Keep the tested summation variants separate from contour construction/solves.
include("quadrature_summation.jl")

function (F::Quadrature{T})(res::Vector{T}) where T <: Number
    # FIX: Group exponential growth, compensate sums, and reject unresolved cancellation.
    quadrature_sum!(res, F)
end

# s is twice the physical spin; L counts the nonzero entries of J.
function quad_form(s::Int, L::Int, J::Matrix{Float64}, q::Tuple{<:Real,<:Real},
                   b::TensorTrain{T}, A::TensorTrainMatrix{T}, t::Vector{Float64};
                   quadn0=(32,16), epsilon=1e-8, verbose=false, maxrefinements=8) where T <: Number

    H = construct_hamiltonian(J, s)
    shft = q .* (s^2 *sum(abs, J)*0.25)

    kappa      = ((q[1]+1)/(q[1]-1), hypot(1, (q[1]+1)/q[2]))
    result     = zeros(T, length(t))
    new_result = zeros(T, length(t))
    F          = Quadrature(A, H, b, t, kappa, shft, quadn0, epsilon;
                                                       verbose=verbose)
    F(result)
    for _ in 1:maxrefinements 
        update!(F, new_result)
        difference = maximum(abs, new_result .- result) 
        println("diff: $difference")
        result .= new_result
        if difference <= 10 * epsilon
            return result 
        end
    end
    error("contour quadrature did not converge within maxrefinements=$maxrefinements")
end

function main() 
    T = ComplexF64
    d = 10
    s = 2
    nk = s+1
    n = fill(nk, d)
    r = ones(Int, d+1)
    r[2:end-1] .= 2
    J = zeros(Float64, d, d)
    for k in 1:d-1
        J[k,k+1] = 1.0
    end
    L = count(!iszero, J)
    # A = construct_hamiltonian(J, s)
    A = construct_single(s, d, 4, 1)
    b = TensorTrain(d, n, r; T=T)
    t = [1.0, 10.0]
    q = (2 * 20, 20) 
    result = quad_form(s, L, J, q, b, A, t; verbose=false)
    display(result)
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
