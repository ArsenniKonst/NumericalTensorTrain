using LinearAlgebra

mutable struct Tucker
    r::Vector{Int}
    G::Vector{Float64}

    U::Vector{Matrix{Float64}}

    function Tucker(A::Vector{Float64}, n::Vector{Int}, eps::Float64)
        F::Vector{Matrix{Float64}} = []
        d = length(n)
        r = zeros(Int, d)
        func(x) = (x > eps/d ? 1 : 0)
        for k in 1:d
            U, S, V = svd(reshape(A, n[k], :))
            r[k] =  sum(func.(S))
            push!(F, U[:, 1:r[k]])
            A = V[:, 1:r[k]] * Diagonal(S[1:r[k]])
        end
        new(r, reshape(A, :), F) 
    end
end

function norm(T::Tucker)
    LinearAlgebra.norm(T.G)
end



function (T::Tucker)(ind::Vector{Int})
    @assert length(T.U) == length(ind)
    d   = length(ind)
    tmp = T.G 
    for k in 1:d
        tmp = T.U[k][ind[k], :]' * reshape(tmp, T.r[k], :)
    end
    tmp[1, 1]
end

function main()
    n   = 10
    d   = 3
    eps = 1e-10
    A = [sin(i + j + k) for i in 1:n, j in 1:n, k in 1:n]
    T = Tucker(reshape(A, :), n * ones(Int, 3), eps)
    println(abs(T([1, 5, 3]) - A[1, 5, 3]))
    println(norm(T), " ", LinearAlgebra.norm(A))
    println(T.r)
end
main()
