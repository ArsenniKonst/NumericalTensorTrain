isdefined(@__MODULE__, :TensorTrainModule) || include("tt_cross.jl") # Reuse tensor types.
isdefined(@__MODULE__, :ALSToolsModule) || include("tt_als_utils.jl") # Reuse contractions.
isdefined(@__MODULE__, :QTTMConstruction) || include("qttm_construction.jl") # Reuse contractions.


using LinearAlgebra, Tullio 
import IterativeSolvers, LinearOperators, KrylovKit 
using .TensorTrainModule
import .TensorTrainModule: construct! 
using .ALSToolsModule
using .QTTMConstruction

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
        L[1]   = ones(T, 1, 1, 1) # Preserve the scalar type.
        R[end] = ones(T, 1, 1, 1) # Preserve the scalar type.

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
    # G .*= 2.0^B.E
end


struct MatvecTmp{T <: Number}
    tmp1::Matrix{T}
    tmp2::Matrix{T}
    tmp3::Matrix{T}
    w   ::Vector{T}

    function MatvecTmp(za, zb, Ra, Rb, ra, rb; T::Type{<:Number})
        w    = zeros(T, za * Ra * ra) 
        tmp1 = zeros(T, za, Rb * rb) 
        tmp2 = zeros(T, Ra, rb * za) 
        tmp3 = zeros(T, ra, za * Ra) 
        new{T}(tmp1, tmp2, tmp3, w)
    end
end 



function matvec!(res::AbstractVecOrMat{T}, M::MatvecTmp{T}, B::EigenMatrix{T}, v::AbstractVecOrMat{T}, a::T, b::T) where T<:Number 
    za, zb = size(B.L[B.k], 1), size(B.L[B.k], 2)
    ra, rb = size(B.R[B.k], 2), size(B.R[B.k], 3)
    Ra, Rb = size(B.A[B.k], 2), size(B.A[B.k], 3)

    # @assert length(v)   == zb * Rb * rb
    # @assert length(res) == za * Ra * ra
    fill!(M.w, zero(T)) 

    R1 = size(B.L[B.k], 3)
    R2 = size(B.R[B.k], 1)
    for i in 1:R1
        mul!(M.tmp1, B.L[B.k][:, :, i], reshape(v,     zb, :)) # r^4
        for j in 1:R2
            mul!(M.tmp2, B.A[B.k][i, :, :, j], reshape(transpose(M.tmp1), Rb, :)) # r^4
            mul!(M.tmp3, B.R[B.k][j, :, :],    reshape(transpose(M.tmp2), rb, :)) # r^4
            M.w   .+= @views reshape(transpose(M.tmp3), :)
        end
    end 
    # w   .*= 2.0^B.E 
    if iszero(b)
        res .= a .* M.w
    else
        res .= a .* M.w .+ b .* res
    end
end

function LinearAlgebra.mul!(res::AbstractVecOrMat{T}, M::MatvecTmp{T}, B::EigenMatrix{T}, v::AbstractVecOrMat{T}, a::T=one(T), b::T=zero(T)) where T<:Number 
    if v isa AbstractMatrix 
        @assert res isa AbstractMatrix && size(res) == size(v) 
        for j in axes(v, 2) 
            @views matvec!(res[:,j], M, B, v[:,j], a, b)         
        end 
        return res 
    end 
    matvec!(res, M, B, v, a, b)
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
        # G = @views 2.0^B.E .* reshape(M, za * na, :)
        G = @views reshape(M, za * na, :)
        H = copy(V)
        for p in 1:size(V, 4)
            @views H[:, : , :, p] .*= B.eigen[p]
        end
        H = @views reshape(H, size(H, 1) * size(H, 2), :)
        return compress_right!([H -G], rk, epsilon)
        
    else
        rb, nb = size(B.A[B.k], 2), size(B.R[B.k], 2)
        @tullio M[l, p, r, i, c] :=  B.A[B.k][l, i, j, m] * B.R[B.k][m, c, d] * V[p, r, j, d]
        # G = @views 2.0^B.E .* reshape(M, :, rb * nb)
        G = @views reshape(M, :, rb * nb)
        H = copy(V)
        for p in 1:size(V, 1)
            @views H[p, :, :, :] .*= B.eigen[p]
        end
        H = @views reshape(H, :, size(H, 3) * size(H, 4))
        return compress_left!([H ; -G], rk, epsilon)
    end
end

function solve!(M::EigenMatrix{T}, V::Array{T, 4}; crit_size=2000) where T<:Number
    n = M.cursize[M.k][1] # Inspect the local size without assembling G.
    1 <= M.p <= n || throw(ArgumentError("Local space cannot hold p eigenvectors")) # Validate both solver paths.
    if n <= crit_size
        G = zeros(T, n, n) 
        construct!(M, G) 
        λ, Q = eigen!(Hermitian(G), (n-M.p+1):n) 
    else 

        za, zb = size(M.L[M.k], 1), size(M.L[M.k], 2)
        ra, rb = size(M.R[M.k], 2), size(M.R[M.k], 3)
        Ra, Rb = size(M.A[M.k], 2), size(M.A[M.k], 3)
        N = MatvecTmp(za, zb, Ra, Rb, ra, rb; T=T)

        X0 = Matrix(qr(randn(T, n, M.p)).Q) 
        Y0 = similar(X0)
        mul!(Y0, N, M, X0) 
        scale = norm(Y0) / sqrt(M.p) 
        scale = iszero(scale) ? one(scale) : scale 

        
        op = LinearOperators.LinearOperator(T, n, n, T <: Real, true, 
                              # (y, v, a, b) -> mul!(y, M, v, a, b))
                              (y, v, a, b) -> mul!(y, N, M, v, a/scale, b)) 


        krylovdim = min(n, max(30, 6*M.p)) 
        if M.p == 1 
            start = X0[:,1]
            alg = KrylovKit.Lanczos(; tol=1e-6, maxiter=500, krylovdim, orth=KrylovKit.ModifiedGramSchmidt2()) 
        else 
            start = KrylovKit.Block([X0[:,j] for j in 1:M.p]) 
            alg = KrylovKit.BlockLanczos(; tol=1e-6, qr_tol=1e-12, maxiter=500, krylovdim, orth=KrylovKit.ModifiedGramSchmidt2()) 
        end 
        values, vectors, info = KrylovKit.eigsolve(v -> op*v, start, M.p, :LR, alg) 
        info.converged >= M.p || error("Local KrylovKit solve converged only $(info.converged) of $(M.p) eigenpairs") 
        order = sortperm(real.(values[1:M.p])) 
        λ, Q = scale .* real.(values[order]), hcat(vectors[order]...) 
    end 

    if M.dir
        V     .= @views reshape(Q[:, 1:M.p], size(V)) 
    else
        V     .= @views reshape(transpose(Q[:, 1:M.p]), size(V)) 
    end
    M.eigen .= λ[1:M.p]
end



function EVAMEn!(A::TensorTrainMatrix{T}, x::TensorTrain{T}, p::Int; 
                          epsilon=1e-6, mode="svd", rk=3, crit_size=2000)  where T<:Number

    @assert x.d == A.d
    d = x.d
    orthogonalize!(x, (1, 1))
    if p > 1 && x.n[1] == p*A.m[1] # Unpack a previous sweep's block.
        x.U[1] = copy(reshape(x.U[1], x.r[1], A.m[1], p, x.r[2])[:,:,1,:]) # First core is reoptimized.
        x.n[1] = A.m[1] # Restore the physical dimension.
        x.orthmode = (1,1) # Remaining cores are right orthonormal.
    end
    x.n == A.m || throw(DimensionMismatch("Tensor and matrix modes disagree")) # Check physical modes.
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

    V    = zeros(T, x.r[1], x.n[1], x.r[2], p) # Site one uses the forward layout.
    solve!(M, V; crit_size=crit_size)
    W    = zeros(T, x.r[1], x.n[1], p, x.r[2])
    permutedims!(W, V, [1, 2, 4, 3]) # Pack physical and block indices together.
    res  = @views reshape(W, 1, p * x.n[1], x.r[2])
    x.U[1] = res # Keep the normalized eigenvectors unscaled.
    x.n[1] *= p # Record the packed physical dimension.
    x.E = 0 # The local eigenvectors are normalized.
    x.orthmode = (1,1) # The block remains at site one.

    (2.0^M.E) .* M.eigen
end


function
eigen_residuals(A::TensorTrainMatrix{T}, X::Vector{TensorTrain{T}}, eigen::Vector{T}, error::Float64) where T<:Number
    should_stop = true
    for k in 1:length(eigen)
        nrm = frobnorm(X[k])
        err = (frobnorm!(A * X[k] - eigen[k] * X[k]) / (eigen[k] * nrm))
        println(err)
        should_stop &= err < error
    end
    should_stop
end

function main()
    T = Float64
    """
    d = 10
    nk = 10
    r = 1 .* ones(Int, d+1)
    r[1], r[end] = 1, 1

    A = construct_laplace(d, nk; T=T) 
    n     = nk .* ones(Int, d)
    x     = TensorTrain(d, n, r; T=T)
    p     = 10
    """
   
    l  = 5
    Temp  = 0.7
    n_theta = 500
    H = 0.0

    d  = 10
    nk = (l + 1)^2
    A  = qttm_construction(d; Temp=Temp, l_max=l, H=H, n_theta=n_theta)
    orthogonalize!(A, (1, 1))

    n  = nk .* ones(Int, d)
    r  = ones(Int, d+1)
    x  = TensorTrain(d, n, r; T=T)
    p  = 3


    epsilon = 1e-3
    iter    = 1
    maxiter = 4
    eigen = zeros(T, p)
    while iter <= maxiter 
        @time eigen .= EVAMEn!(A, x, p; epsilon=epsilon, mode="svd", rk=5, crit_size=2000)
        compress!(x, epsilon; restore_ortho=true)
        println(x.r)
        println(log.(eigen) ./ d)
        iter += 1
        X::Vector{TensorTrain{T}} = []
        for k in 1:p
            fircore  = reshape(x[1], x.r[1], n[1], p, x.r[2])[:, :, k, :]
            cores    = copy.(x.U)
            cores[1] = fircore
            push!(X, TensorTrain(cores, x.E, x.orthmode))
        end
        if eigen_residuals(A, X, eigen, epsilon)
            break
        end
    end
end
main()
