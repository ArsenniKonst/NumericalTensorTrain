include("tt_cross.jl")
include("tt_als_utils.jl")


using LinearAlgebra, Tullio, LinearOperators, IterativeSolvers
using .TensorTrainModule
using .ALSToolsModule

mutable struct EigenMatrix{T <: Number}
    d      ::Int
    cursize::Vector{Tuple{Int, Int}}
    L      ::Vector{Array{T, 3}}
    R      ::Vector{Array{T, 3}}
    A      ::TensorTrainMatrix{T}
    eigen  ::Vector{T}
    dir    ::Bool
    k      ::Int
    p      ::Int
    E      ::Int

    function EigenMatrix(A::TensorTrainMatrix{T}, x::TensorTrain{T}, p::Int; init_dir=true) where T<:Number
        @assert A.d == x.d
        d = x.d
        cursize = [(x.r[s] * A.m[s] * x.r[s+1], x.r[s] * A.m[s] * x.r[s+1]) for s in 1:d]
        L::Vector{Array{T, 3}} = [zeros(T, x.r[s], x.r[s], A.r[s])       for s in 1:d]
        R::Vector{Array{T, 3}} = [zeros(T, A.r[s+1], x.r[s+1], x.r[s+1]) for s in 1:d]
        L[1]   = reshape([1.0], 1, 1, 1)
        R[end] = reshape([1.0], 1, 1, 1)

        if init_dir
            for s in d-1:-1:1
                kronbyvec!(x[s+1], x[s+1], A[s+1], R[s+1], R[s])
            end 
        else 
            for s in 2:d
                vecbykron!(x[s-1], x[s-1], A[s-1], L[s-1], L[s])
            end 
        end
        new{T}(d, cursize, L, R, A, zeros(T, p), init_dir, init_dir ? 1 : d, p, A.E)
    end
end

function construct!(B::EigenMatrix{T}, G::Matrix{T}) where T<:Number
    # n^2r^4R^2
    R1 = size(B.L[B.k], 3)
    R2 = size(B.R[B.k], 1)
    for l in 1:R1, m in 1:R2
        G .+= @views kron(B.R[B.k][m, :, :], B.A[B.k][l, :, :, m], B.L[B.k][:, :, l])
    end
    G .*= 2.0^B.E
end

function update!(B::EigenMatrix{T}, V::Array{T, 3}) where T<:Number
    if B.dir
        B.k += 1

        if size(B.R[B.k-1]) != (B.A.r[B.k], size(V, 3), size(V, 3))
            B.R[B.k-1]       = zeros(T, B.A.r[B.k], size(V, 3), size(V, 3))
            B.L[B.k]         = zeros(T, size(V, 3), size(V, 3), B.A.r[B.k])


            nwsize = ( size(B.L[B.k-1], 1) * B.A.m[B.k-1] * size(B.R[B.k-1], 2),
            size(B.L[B.k-1], 2) * B.A.m[B.k-1] * size(B.R[B.k-1], 3) )
            B.cursize[B.k-1] = nwsize

            nwsize = ( size(B.L[B.k], 1) * B.A.m[B.k] * size(B.R[B.k], 2),
            size(B.L[B.k], 2) * B.A.m[B.k] * size(B.R[B.k], 3) )
            B.cursize[B.k]   = nwsize
        end
        vecbykron!(V, V, B.A[B.k-1], B.L[B.k-1], B.L[B.k])
        B.dir = B.k < B.d
    else
        B.k -= 1

        if size(B.L[B.k+1]) != (size(V, 1), size(V, 1), B.A.r[B.k+1])
            B.L[B.k+1]          = zeros(T, size(V, 1), size(V, 1), B.A.r[B.k+1])
            B.R[B.k]            = zeros(T, B.A.r[B.k+1], size(V, 1), size(V, 1))

            nwsize = ( size(B.L[B.k+1], 1) * B.A.m[B.k+1] * size(B.R[B.k+1], 2),
            size(B.L[B.k+1], 2) * B.A.m[B.k+1] * size(B.R[B.k+1], 3) )
            B.cursize[B.k+1] = nwsize 

            nwsize = ( size(B.L[B.k], 1) * B.A.m[B.k] * size(B.R[B.k], 2),
            size(B.L[B.k], 2) * B.A.m[B.k] * size(B.R[B.k], 3) ) 
            B.cursize[B.k] = nwsize
        end
        kronbyvec!(V, V, B.A[B.k+1], B.R[B.k+1], B.R[B.k])
        B.dir = (B.k <= 1)
    end
end


function grad_info(B::EigenMatrix{T}, V::Array{T, 4}, rk::Int, epsilon::Float64) where T<:Number
    if B.dir
        za, na = size(B.L[B.k], 1), size(B.A[B.k], 2)
        @tullio M[a, i, m, r, p] := B.L[B.k][a, b, l] * B.A[B.k][l, i, j, m] * V[b, j, r, p]
        G = @views 2.0^B.E .* reshape(M, za * na, :)
        H = copy(V)
        for p in 1:size(V, 4)
            @views H[:, : , :, p] .*= B.eigen[p]
        end
        H = @views reshape(H, size(H, 1) * size(H, 2), :)
        return compress_right!([H -G], rk, epsilon)
        
    else
        rb, nb = size(B.A[B.k], 2), size(B.R[B.k], 2)
        @tullio M[l, p, r, i, c] :=  B.A[B.k][l, i, j, m] * B.R[B.k][m, c, d] * V[p, r, j, d]
        G = @views 2.0^B.E .* reshape(M, :, rb * nb)
        H = copy(V)
        for p in 1:size(V, 1)
            @views H[p, :, :, :] .*= B.eigen[p]
        end
        H = @views reshape(H, :, size(H, 3) * size(H, 4))
        return compress_left!([H ; -G], rk, epsilon)
    end
end

function solve!(M::EigenMatrix{T}, V::Array{T, 4}; crit_size=2000) where T<:Number
    G      = zeros(T, M.cursize[M.k])
    construct!(M, G)
    λ, Q = LAPACK.syevd!('V', 'U', G)
    if M.dir
        V     .= @views reshape(Q[:, end-M.p+1:end], size(V)) 
    else
        V     .= @views reshape(transpose(Q[:, end-M.p+1:end]), size(V))
    end
    M.eigen .= λ[1:M.p]
end



function EVAMEn!(A::TensorTrainMatrix{T}, x::TensorTrain{T}, p::Int; 
                          epsilon=1e-6, mode="svd", rk=3, crit_size=2000)  where T<:Number

    @assert x.d == A.d
    d = x.d
    orthogonalize!(x, (1, 1))
    M = EigenMatrix(A, x, p) 
    stpeps = epsilon / sqrt(d-1)
    x.E = 0
    eigenval = zeros(T, p)

    for k in 1:d-1
        V          = zeros(T, x.r[k], x.n[k], x.r[k+1], p)
        solve!(M, V; crit_size=crit_size)

        W          = grad_info(M, V, rk, stpeps)
        vagon      = [reshape(V, :, x.r[k+1]*p) W]
        res        = compress_right!(vagon, -1, stpeps)

        x.U[k]     = reshape(res, x.r[k], x.n[k], :)
        x.r[k+1]   = size(x[k], 3)
        x.orthmode = (k+1, k+1)
        update!(M, x.U[k])
    end

    for k in d:-1:2   
        V          = zeros(T, p, x.r[k], x.n[k], x.r[k+1])
        solve!(M, V; crit_size=crit_size)
        
        W          = grad_info(M, V, rk, stpeps)
        vagon      = [reshape(V, p*x.r[k], :) ; W]
        res        = compress_left!(vagon, -1, stpeps)

        x.U[k]     = reshape(res, :, x.n[k], x.r[k + 1])
        x.r[k]     = size(x[k], 1) 
        x.orthmode = (k-1, k-1)
        update!(M, x.U[k])
    end

    V    = zeros(T, p, x.r[1], x.n[1], x.r[2])
    solve!(M, V; crit_size=crit_size)
    W    = zeros(T, x.r[1], x.n[1], p, x.r[2])
    permutedims!(W, V, [2, 3, 1, 4])
    res  = @views reshape(W, 1, p * x.n[1], x.r[2])
    x[1]    = res
    # x.n[1] *= p

    M.eigen
end

function main()
    T = Float64
    d = 7
    n = 10
    r = 1 .* ones(Int, d+1)
    r[1], r[end] = 1, 1

    A = construct_laplace(d, n; T=T) 
    # f = FuncTensor(n.* ones(Int, d), x::Vector{Int} -> sqrt(sum(x)), T)
    # A = rand_sym_mat(f; epsilon=1e-8)
    x     = TensorTrain(d, n .* ones(Int, d), r; T=T)
    p     = 10
    
    epsilon = 1e-6
    iter    = 1
    maxiter = 8
    # println(rhsnrm)
    while iter <= maxiter 
        
        @time eigen = EVAMEn!(A, x, p; epsilon=epsilon, mode="svd", rk=3, crit_size=3000)
        println(eigen)
        iter += 1
    end
    x.n[1] *= p
end
main()
