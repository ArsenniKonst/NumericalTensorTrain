using  LinearAlgebra, Tullio
import Base: -, +, *

function normalize!(V::Matrix{Float64})
    V .= V * Diagonal([1/norm(V[:, k]) for k in 1:size(V, 2)])
end

mutable struct Candecomp
    r::Int
    d::Int
    U::Vector{Matrix{Float64}}

    function Candecomp(U::Vector{Matrix{Float64}})
        for k in 1:length(U)
            @assert size(U[k], 2) == size(U[1], 2)
        end
        new(size(U[1], 2), length(U), U)
    end
end

function convolution(B::Candecomp, k::Int, v::Vector{Float64})
    W::Vector{Matrix{Float64}} = []

    D = Diagonal(transpose(B[k]) * v)
    for l in 1:B.d
        if l != k
            push!(W, B[l])
        end
    end
    W[1] = W[1] * D
    Candecomp(W)
end

function rid_off_norms!(B::Candecomp, k::Int)
    @assert k <= B.d && k >= 1
    for l in 1:B.d
        if l != k
            normalize!(B[l])
        end
    end
end


function norm(U::Candecomp)
    M = ones(Float64, (U.r, U.r))
    for k in 1:U.d
        M .*= U[k]' * U[k]
    end
    sqrt(abs(sum(M)))
end

function norm(U::Vector{Float64})
    LinearAlgebra.norm(U)
end


function vectorize!(A::Candecomp, M::Vector{Float64})
    for a in 1:A.r
        cur = [1.0]
        for k in A.d:-1:1
            cur = kron(cur, A[k][:, a])
        end
        M .+= cur
    end
end

function Base.getindex(A::Candecomp, k::Int)
    @assert abs(k) <= A.d
    @assert k != 0
    (k < 0 ? A.U[A.d + k + 1] : A.U[k])
end

function Base.setindex!(A::Candecomp, V::Matrix{Float64}, k::Int)
    @assert abs(k) <= A.d
    @assert k != 0
    if k < 0 
        A.U[A.d + k + 1] .= V
    else
        A.U[k] .= V
    end
end

function Base.:-(A::Candecomp, B::Candecomp)
    @assert A.d == B.d
    @assert size(A[1], 1) == size(B[1], 1)
    W::Vector{Matrix{Float64}} = [[A[1] -B[1]]]
    for k in 2:A.d
        @assert size(A[k], 1) == size(B[k], 1)
        push!(W, [A[k] B[k]])
    end
    Candecomp(W)
end

function Base.:+(A::Candecomp, B::Candecomp)
    @assert A.d == B.d
    W::Vector{Matrix{Float64}} = []
    for k in 1:A.d
        @assert size(A[k], 1) == size(B[k], 1)
        push!(W, [A[k] B[k]])
    end
    Candecomp(W)
end 

function Base.:*(alpha::Float64, A::Candecomp)
    W     = deepcopy(A.U)
    W[1] *= alpha
    Candecomp(W)
end




mutable struct LocalMatrix
    L::Matrix{Float64}
    R::Vector{Matrix{Float64}}
    
    function LocalMatrix(A::Candecomp)
        r = A.r
        d = A.d
        L = ones(Float64, (r, r))
        R = [ones(Float64, (r, r))]
        for k in 1:(d - 1)
            push!(R, R[k] .* (A[-k]' * A[-k]))
        end
        new(L, R)
    end    
end

function update!(B::LocalMatrix, V::Matrix{Float64})
    B.L .*= V' * V
    pop!(B.R)
end

function construct!(B::LocalMatrix, M::Matrix{Float64})
    M .= B.L .* B.R[end]
end






abstract type LocalRight end

mutable struct LocalRightCanonic <: LocalRight
    L   ::Matrix{Float64}
    R   ::Vector{Matrix{Float64}}
    A   ::Candecomp
    
    function LocalRightCanonic(A::Candecomp, B::Candecomp)
        rA = A.r
        r  = B.r
        d  = A.d
        @assert d == B.d

        L = ones(Float64, (r, rA))
        R = [ones(Float64, (r, rA))]
        for k in 1:(d - 1)
            push!(R, R[k] .* (B[-k]' * A[-k]))
        end
        new(L, R, A)
    end
end

function update!(F::LocalRightCanonic, U::Matrix{Float64})
    F.L .*= U' * F.A[-length(F.R)]    
    pop!(F.R)
end

function construct!(F::LocalRightCanonic, U::Matrix{Float64})
    U .= (F.L .* F.R[end]) * transpose(F.A[-length(F.R)])
end

mutable struct LocalRightDense <: LocalRight
    R::Vector{Matrix{Float64}}
    r::Int
    d::Int
    
    function LocalRightDense(A::Vector{Float64}, B::Candecomp)
        R::Vector{Matrix{Float64}} = [reshape(A, size(B[1], 1), :), reshape(A, :, size(B[-1], 1)) * B[-1]]
        for k in 2:(B.d - 1)
            n      = size(B[-k], 1) 
            hndl   = reshape(R[end], :, n, B.r)
            M      = zeros(size(hndl, 1), B.r)
            for a in 1:B.r
                M[:, a] = hndl[:, :, a] * B[-k][:, a]
            end
            push!(R, M)
        end
        new(R, B.r, B.d)
    end
end

function update!(F::LocalRightDense, U::Matrix{Float64})
    pop!(F.R)
    if length(F.R) < 1
        return
    end

    n  = size(U, 1)

    st = (length(F.R) == F.d - 1 ? 2 : 1) 
    for k in st:length(F.R)
        hndl = reshape(F.R[k], n, :, F.r)
        M    = zeros(size(hndl, 2), F.r)
        for a in 1:F.r
            M[:, a] = transpose(U[:, a]) * hndl[:, :, a]
        end
        F.R[k] = M 
    end

    if length(F.R) == F.d - 1
        M    = zeros(size(F.R[1], 2), F.r)
        for a in 1:F.r
            M[:, a] = transpose(U[:, a]) * F.R[1]
        end
        F.R[1] = M
    end
end

function construct!(F::LocalRightDense, Y::Matrix{Float64})
    Y .= transpose(F.R[end])
end





Tensor = Union{Candecomp, Vector{Float64}}

function difnrm(A::Tensor, B::Candecomp)
    if A isa Candecomp
        return norm(A - B)
    else
        C = zeros(length(A))
        vectorize!(B, C)
        return norm(A - C)
    end
end


mutable struct LocalSystem
    r  ::Int
    n  ::Vector{Int}
    d  ::Int
    B  ::LocalMatrix
    F  ::LocalRight
    stp::Int
    
    function LocalSystem(A::Tensor, B::Candecomp)
        X = LocalMatrix(B)
        n = [size(B[k], 1) for k in 1:B.d]

        if A isa Candecomp 
            return new(B.r, n, B.d, X, LocalRightCanonic(A, B), 1)
        else
            return new(B.r, n, B.d, X, LocalRightDense(A, B), 1)
        end
    end
end

function update!(iter::LocalSystem, U::Matrix{Float64})
    update!(iter.B, U)
    update!(iter.F, U)
    iter.stp += 1
end

function solve!(iter::LocalSystem, V::Matrix{Float64})
    @assert iter.stp <= iter.d
    X = zeros(iter.r, iter.r)
    Y = zeros(iter.r, iter.n[iter.stp])
    construct!(iter.F, Y)
    construct!(iter.B, X)
    
    V .= transpose((X + 1e3 * eps(Float64) * I) \ Y)
end




function ALS!(A::Tensor, B::Candecomp, acc::Float64, maxit::Int)
    Anrm = norm(A) 
    nrm     = acc + 1.0
    stp       = 0
    while nrm >= acc && stp < maxit
        rid_off_norms!(B, 1)
        iter = LocalSystem(A, B)
        for k in 1:B.d
            V = zeros(size(B[k], 1), B.r)
            solve!(iter, V)
            if k != B.d
                normalize!(V)
            end
            B[k] = V 
            update!(iter, V)
        end 
        stp += 1
        nrm = difnrm(A, B) / Anrm
    end
    
    println("RESULT RELATIVE ERROR : ", nrm)
    println("TOTAL ITERS           : ", stp)
    println("----------------------")
    println()
end

function rand_candecomp(d::Int, n::Int, r::Int)
    T = randn(d, n, r)
    U = [T[k, :, :] for k in 1:d]
    Candecomp(U)
end



delta(i, j) = (i == j ? 1.0 : 0.0)

function fast_mult_test(d::Int, n::Int, r::Int; acc=1e-9, maxint=1000, p=0)
    C = reshape([delta(p, i) * delta(q, r) * delta(s, j) for i in 1:n, j in 1:n, p in 1:n,
        q in 1:n, r in 1:n, s in 1:n], n^6)
    B = rand_candecomp(d, n^2, r + p)
    ALS!(C, B, acc, maxint)  

    for k in 1:B.d
        display(B[k])
    end
    println("\n")


    A = randn(n, n)
    M = randn(n, n)
    R = A * M    

    a = reshape(A, n^2)
    m = reshape(M, n^2)
    W = convolution(B, 2, a)
    F = convolution(W, 2, m)
    H = F[1] * ones(F.r)
    H = reshape(H, n , n)
    println("ERROR IN MATRIX MULTIPLICATION")
    println(LinearAlgebra.norm(H - R))
    println("------------------------------\n\n")
end

function trivial_case_test_candecomp(d::Int, n::Int, r::Int; acc=1e-9, maxint=1000, p=0)
    A = rand_candecomp(d, n, r)
    A = A + A
    B = rand_candecomp(d, n, r + p) 
    ALS!(A, B, acc, maxint)    
end

function trivial_case_test_tensor(d::Int, n::Int, r::Int; acc=1e-9, maxint=1000, p=0)
    A = rand_candecomp(d, n, r)
    A = A + A
    B = rand_candecomp(d, n, r + p) 
    
    C = zeros(n^d)
    vectorize!(A, C)
    ALS!(C, B, acc, maxint)
end

function norm_test(d::Int, n::Int, r::Int; acc = 1e-9)
    A = rand_candecomp(d, n, r)
    C = zeros(n^d)
    vectorize!(A, C)
    nrm = norm(C)
    @assert abs(norm(A) - nrm) <= acc/nrm
end

d, n, r = 3, 2, 7
norm_test(d, n, r)
println("d : ", d, "; n : ", n, "; r : ", r, "\n")
println("FAST MULTIPLICATION TEST")
fast_mult_test(d, n, r; maxint=50000, acc=1e3 * eps(Float64))

println("CANDECOMP ALS TEST")
trivial_case_test_candecomp(d, n, r)
println("TENSOR ALS TEST")
trivial_case_test_tensor(d, n, r)
