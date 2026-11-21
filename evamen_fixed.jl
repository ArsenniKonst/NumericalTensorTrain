# Corrected EVAMEn; including this file never runs a demonstration.
if !isdefined(@__MODULE__, :TensorTrainModule)
    include("tt_cross_fixed.jl")
elseif !isdefined(TensorTrainModule, :FIXED_IMPLEMENTATION)
    error("Load evamen_fixed.jl in a fresh session, without the original tt_cross.jl")
end
if !isdefined(@__MODULE__, :ALSToolsModule)
    include("tt_als_utils.jl")
end
using LinearAlgebra, Random
using IterativeSolvers: lobpcg
using .TensorTrainModule
using .ALSToolsModule: vecbykron!, kronbyvec!
import .TensorTrainModule: construct!

mutable struct EigenMatrix{T <: Number, RT <: Real}
    d      ::Int
    cursize::Vector{Tuple{Int, Int}}
    L      ::Vector{Array{T, 3}}
    R      ::Vector{Array{T, 3}}
    A      ::TensorTrainMatrix{T}
    eigen  ::Vector{RT}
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
        L[1]   = ones(T, 1, 1, 1)
        R[end] = ones(T, 1, 1, 1)

        if init_dir
            for s in d-1:-1:1
                kronbyvec!(x[s+1], x[s+1], A[s+1], R[s+1], R[s])
            end 
        else 
            for s in 2:d
                vecbykron!(x[s-1], x[s-1], A[s-1], L[s-1], L[s])
            end 
        end
        RT = typeof(real(zero(T)))
        new{T,RT}(d, cursize, L, R, A, zeros(RT, p), init_dir, init_dir ? 1 : d, p, A.E)
    end
end

function construct!(B::EigenMatrix{T}, G::Matrix{T}) where T<:Number
    fill!(G, zero(T))
    # Explicit dense path, used only for small local eigenproblems.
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
        fill!(B.L[B.k], zero(T))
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
        fill!(B.R[B.k], zero(T))
        kronbyvec!(V, V, B.A[B.k+1], B.R[B.k+1], B.R[B.k])
        B.dir = (B.k <= 1)
    end
end


# Matrix-free application of L ⊗ local operator ⊗ R, in first-index-fastest order.
struct ReducedEigenOperator{T} <: AbstractMatrix{T}
    L::Array{T,3}
    core::Array{T,4}
    R::Array{T,3}
    E::Int
end
Base.size(B::ReducedEigenOperator) = (size(B.L,1)*size(B.core,2)*size(B.R,2),
                                     size(B.L,2)*size(B.core,3)*size(B.R,3))
Base.size(B::ReducedEigenOperator, k::Integer) = k <= 2 ? size(B)[k] : 1
LinearAlgebra.ishermitian(::ReducedEigenOperator) = true
LinearAlgebra.issymmetric(::ReducedEigenOperator{T}) where T = T <: Real
function reduced_mul!(Y::AbstractVecOrMat, B::ReducedEigenOperator{T}, X::AbstractVecOrMat,
                      alpha::Number, beta::Number) where T
    size(X,1) == size(B,2) && size(Y,1) == size(B,1) || throw(DimensionMismatch("local matvec"))
    batch = size(X,2)
    size(Y,2) == batch || throw(DimensionMismatch("local block width"))
    al, bl = size(B.L,1), size(B.L,2)
    ar, br = size(B.R,2), size(B.R,3)
    ni, nj = size(B.core,2), size(B.core,3)
    result = zeros(T,al,ni,ar,batch)
    for l in axes(B.core,1), m in axes(B.core,4)
        left = reshape(view(B.L,:,:,l)*reshape(X,bl,:),al,nj,br,batch)
        physical = view(B.core,l,:,:,m)*reshape(permutedims(left,(2,1,3,4)),nj,:)
        right_input = permutedims(reshape(physical,ni,al,br,batch),(3,2,1,4))
        right = view(B.R,m,:,:)*reshape(right_input,br,:)
        result .+= permutedims(reshape(right,ar,al,ni,batch),(2,3,1,4))
    end
    if iszero(beta)
        Y .= alpha .* exp2(B.E) .* reshape(result,size(Y))
    else
        Y .= alpha .* exp2(B.E) .* reshape(result,size(Y)) .+ beta .* Y
    end
    Y
end
LinearAlgebra.mul!(Y::AbstractMatrix, B::ReducedEigenOperator, X::AbstractMatrix, a::Number, b::Number) = reduced_mul!(Y,B,X,a,b)
LinearAlgebra.mul!(Y::AbstractVector, B::ReducedEigenOperator, X::AbstractVector, a::Number, b::Number) = reduced_mul!(Y,B,X,a,b)
LinearAlgebra.mul!(Y::AbstractMatrix, B::ReducedEigenOperator, X::AbstractMatrix) = reduced_mul!(Y,B,X,true,false)
LinearAlgebra.mul!(Y::AbstractVector, B::ReducedEigenOperator, X::AbstractVector) = reduced_mul!(Y,B,X,true,false)
function Base.:*(B::ReducedEigenOperator{T}, X::AbstractMatrix) where T
    mul!(zeros(T,size(B,1),size(X,2)),B,X)
end
function Base.:*(B::ReducedEigenOperator{T}, X::AbstractVector) where T
    mul!(zeros(T,size(B,1)),B,X)
end

"""Solve the local problem; all block cores use layout (left, physical, right, p)."""
function solve!(M::EigenMatrix{T}, V::Array{T,4}; crit_size=2000, local_tol=1e-10,
                local_maxiter=300, rng=Random.default_rng()) where T
    q = M.cursize[M.k][1]
    1 <= M.p <= q || throw(ArgumentError("local dimension $q cannot hold $(M.p) eigenvectors; increase initial ranks"))
    size(V) == (size(M.L[M.k],1),M.A.m[M.k],size(M.R[M.k],2),M.p) ||
        throw(DimensionMismatch("block layout must be (left, physical, right, p)"))
    if q <= crit_size || q < 3*M.p
        G=zeros(T,q,q); construct!(M,G)
        norm(G-G') <= 100*eps(real(float(one(T))))*q*max(norm(G),1) ||
            throw(ArgumentError("EVAMEn requires a Hermitian operator"))
        F=eigen(Hermitian(G),1:M.p)
        M.eigen .= F.values
        V .= reshape(F.vectors,size(V))
    else
        operator=ReducedEigenOperator(M.L[M.k],M.A[M.k],M.R[M.k],M.E)
        initial=randn(rng,T,q,M.p)
        result=lobpcg(operator,false,initial;tol=local_tol,maxiter=local_maxiter)
        result.converged || error("local LOBPCG did not converge in $local_maxiter iterations")
        # IterativeSolvers stores Ritz values in the vector element type, which
        # may be complex even though this is a Hermitian eigenproblem.
        values=real.(result.λ)
        order=sortperm(values)
        M.eigen .= values[order]
        V .= reshape(result.X[:,order],size(V))
    end
    V
end

function merged_operator_core(A, B)
    middle=size(A,4)
    combined=reshape(A,:,middle)*reshape(B,middle,:)
    six=reshape(combined,size(A,1),size(A,2),size(A,3),size(B,2),size(B,3),size(B,4))
    reshape(permutedims(six,(1,2,4,3,5,6)),size(A,1),size(A,2)*size(B,2),
            size(A,3)*size(B,3),size(B,4))
end

# Equation (3.16), formed in the neighboring two-core space. Keeping the residual
# separate from the iterate prevents large residual factors from erasing V.
function grad_info(B::EigenMatrix{T}, V::Array{T,4}, neighbor::Array{T,3},
                   rk::Int, epsilon::Real) where T
    if B.dir
        k=B.k; al,n1,bond,p=size(V); n2,ar=size(neighbor,2),size(neighbor,3)
        W=zeros(T,al,n1,n2,ar,p)
        for j in 1:p
            W[:,:,:,:,j] .= reshape(reshape(V[:,:,:,j],al*n1,bond)*reshape(neighbor,bond,:),al,n1,n2,ar)
        end
        operator=ReducedEigenOperator(B.L[k],merged_operator_core(B.A[k],B.A[k+1]),B.R[k+1],B.E)
    else
        k=B.k; bond,n2,ar,p=size(V); al,n1=size(neighbor,1),size(neighbor,2)
        W=zeros(T,al,n1,n2,ar,p)
        for j in 1:p
            W[:,:,:,:,j] .= reshape(reshape(neighbor,al*n1,bond)*reshape(V[:,:,:,j],bond,:),al,n1,n2,ar)
        end
        operator=ReducedEigenOperator(B.L[k-1],merged_operator_core(B.A[k-1],B.A[k]),B.R[k],B.E)
    end
    flat=reshape(W,:,p)
    applied=operator*flat
    residual=flat*Diagonal(B.eigen)-applied
    threshold=epsilon*max(norm(applied),norm(flat*Diagonal(B.eigen)))
    if rk == 0 || norm(residual) <= threshold
        return B.dir ? zeros(T,al*n1,0) : zeros(T,0,n2*ar)
    end
    unfolding = if B.dir
        reshape(residual,al*n1,:)
    else
        reshape(permutedims(reshape(residual,al*n1,n2*ar,p),(1,3,2)),:,n2*ar)
    end
    F=svd(unfolding)
    rank=min(rk,TensorTrainModule.truncation_rank(F.S,threshold))
    B.dir ? F.U[:,1:rank] : Matrix(F.Vt[1:rank,:])
end

function enriched_columns(V, correction, epsilon, maxrank)
    F=svd(V)
    r=TensorTrainModule.truncation_rank(F.S,epsilon*norm(V))
    r <= maxrank || throw(ArgumentError("maxrank would discard the optimized block; increase maxrank"))
    Q=F.U[:,1:r]
    if size(correction,2) == 0 || r == maxrank || r == size(Q,1)
        return Q
    end
    Z=correction-Q*(Q'*correction)
    Z-=Q*(Q'*Z)
    S=svd(Z)
    threshold=100*eps(real(float(one(eltype(V)))))*max(size(Z)...)*max(norm(correction),1)
    extra=min(count(>(threshold),S.S),maxrank-r,size(Q,1)-r)
    extra == 0 ? Q : hcat(Q,S.U[:,1:extra])
end

function evamen_sweep!(A::TensorTrainMatrix{T}, x::TensorTrain{T}, p::Int;
                       epsilon, rk, crit_size, maxrank, local_tol, local_maxiter, rng) where T
    # x may contain an ordinary initial guess or a previously packed block.
    orthogonalize!(x,(1,1))
    M=EigenMatrix(A,x,p)
    n=A.m
    x.n=copy(n)
    x.E=0
    stepeps=epsilon/sqrt(max(1,A.d-1))
    for k in 1:A.d-1
        V=zeros(T,x.r[k],n[k],x.r[k+1],p)
        solve!(M,V;crit_size,local_tol,local_maxiter,rng)
        correction=grad_info(M,V,x.U[k+1],rk,stepeps)
        basis=enriched_columns(reshape(V,x.r[k]*n[k],:),correction,stepeps,maxrank)
        x.U[k]=reshape(basis,x.r[k],n[k],:)
        x.r[k+1]=size(basis,2)
        x.orthmode=(k+1,k+1)
        update!(M,x.U[k])
    end
    for k in A.d:-1:2
        V=zeros(T,x.r[k],n[k],x.r[k+1],p)
        solve!(M,V;crit_size,local_tol,local_maxiter,rng)
        correction=grad_info(M,V,x.U[k-1],rk,stepeps)
        unfold=reshape(permutedims(V,(1,4,2,3)),x.r[k]*p,:)
        basis=enriched_columns(Matrix(unfold'),Matrix(correction'),stepeps,maxrank)
        x.U[k]=reshape(Matrix(basis'),:,n[k],x.r[k+1])
        x.r[k]=size(basis,2)
        x.orthmode=(k-1,k-1)
        update!(M,x.U[k])
    end
    V=zeros(T,1,n[1],x.r[2],p)
    solve!(M,V;crit_size,local_tol,local_maxiter,rng)
    x.U[1]=reshape(permutedims(V,(1,2,4,3)),1,n[1]*p,x.r[2])
    x.n[1]=n[1]*p
    x.orthmode=(1,1)
    copy(M.eigen)
end

"""
    evamen_vectors(A, x, p)

Extract p ordinary tensor trains from the packed result of EVAMEn!. The packed
first physical index is `i₁ + (j-1)*A.m[1]`, where j is the eigenvector number.
The returned tensors own their cores and can be used with A or vectorize!.
"""
function evamen_vectors(A::TensorTrainMatrix{T}, x::TensorTrain{T}, p::Int) where T
    x.n == [A.m[1]*p; A.m[2:end]] || throw(DimensionMismatch("not a packed eigenvector block"))
    block=reshape(x[1],1,A.m[1],p,x.r[2])
    [TensorTrain([j==1 ? copy(block[:,:,i,:]) : copy(x.U[j]) for j in 1:x.d],
                 x.E,x.orthmode) for i in 1:p]
end

function evamen_residuals(A::TensorTrainMatrix{T}, x::TensorTrain{T}, values) where T
    vectors=evamen_vectors(A,x,length(values))
    [begin
        applied=A*vectors[j]
        denominator=max(frobnorm!(deepcopy(applied)),abs(values[j])*frobnorm!(deepcopy(vectors[j])),eps(real(float(one(T)))))
        frobnorm!(applied-T(values[j])*vectors[j])/denominator
    end for j in eachindex(values)]
end

"""
    EVAMEn!(A, x, p; epsilon=1e-6, rk=3, maxsweeps=1, return_info=false, ...)

Unpreconditioned EVAMEn for the p smallest eigenpairs of a Hermitian TT matrix,
using the two-core residual in Kressner et al. (2014), equation (3.16).
Returns eigenvalues, and replaces x by a valid packed TT with first physical
size p*A.m[1]. Pass that same x into subsequent sweeps; do not multiply x.n[1]
yourself. Use evamen_vectors to unpack it. With return_info=true, returns a named
tuple including relative residuals, sweep count, and a convergence flag.

`crit_size` selects dense local solves versus matrix-free LOBPCG. `maxrank` is a
hard cap which raises an error if it cannot preserve the optimized block.
The requested tolerance is a stopping target, not a convergence guarantee.
"""
function EVAMEn!(A::TensorTrainMatrix{T}, x::TensorTrain{T}, p::Int;
                 epsilon=1e-6, mode="svd", rk=3, crit_size=2000,
                 maxsweeps=1, maxrank=typemax(Int), return_info=false,
                 local_tol=min(1e-10,epsilon/100), local_maxiter=300,
                 rng=Random.default_rng()) where T

    A.d == x.d || throw(DimensionMismatch("operator and tensor order"))
    1 <= p <= prod(big.(A.m)) || throw(ArgumentError("invalid eigenvector count"))
    x.n == A.m || x.n == [A.m[1]*p; A.m[2:end]] || throw(DimensionMismatch("physical mode sizes"))
    0 < epsilon < 1 && 0 < local_tol || throw(ArgumentError("positive tolerances required"))
    rk >= 0 && maxsweeps >= 1 && maxrank >= 1 && crit_size >= 0 && local_maxiter >= 1 ||
        throw(ArgumentError("invalid solver limits"))


    mode == "svd" || throw(ArgumentError("only SVD enrichment is implemented"))
    values=zeros(typeof(real(zero(T))),p)
    residuals=fill(Inf,p)
    sweeps=0
    for sweep in 1:maxsweeps
        values=evamen_sweep!(A, x, p; epsilon, rk, crit_size, maxrank, local_tol, local_maxiter, rng)
        sweeps=sweep
        if return_info || maxsweeps > 1
            residuals=evamen_residuals(A,x,values)
            display(residuals)
            maximum(residuals) <= epsilon && break
        end
    end
    return_info ? (;values,residuals,sweeps,converged=maximum(residuals)<=epsilon) : values
end

function main()
    d = 7
    nk = 10
    A = construct_laplace(d, nk)
    n = nk .* ones(Int, d)
    r = ones(Int, d+1)
    p = 7
    x = TensorTrain(d, n, r) 
    EVAMEn!(A, x, p; maxsweeps=10, return_info=true)
end
main()
