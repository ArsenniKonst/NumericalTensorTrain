isdefined(@__MODULE__, :TensorTrainModule) || include("tt_cross.jl") # Reuse tensor types.

module HModule

    using LinearAlgebra
    using ..TensorTrainModule
    export construct_hamiltonian, construct_single

    function spin_mat!(s::Int, Sx::Matrix{ComplexF64},
                           Sy::Matrix{ComplexF64}, Sz::Matrix{ComplexF64})
        secdiag  = [sqrt(j * (s - j + 1)) for j in 1:s]
        Sx      .= Tridiagonal(secdiag, zeros(ComplexF64, s+1), secdiag)
        Sx     .*= 0.5 
        Sy      .= Tridiagonal(secdiag, zeros(ComplexF64, s+1), -secdiag)
        Sy     .*= -0.5im
        Sz      .= Diagonal([s/2 - j + 1 for j in 1:s+1])
    end



    function construct_single(s::Int, d::Int, j::Int, k::Int)
        nk = s+1
        Sx = zeros(ComplexF64, nk, nk)
        Sy = zeros(ComplexF64, nk, nk)
        Sz = zeros(ComplexF64, nk, nk)
    
        spin_mat!(s, Sx, Sy, Sz)
        vecid = Matrix{ComplexF64}(I, nk, nk)
        V = [copy(vecid) for _ in 1:d]
       
        if k == 1 
            V[j] .= Sx
        elseif k == 2
            V[j] .= Sy
        elseif k == 3
            V[j] .= Sz
        end

        cores = [reshape(copy(v), 1, nk^2, 1) for v in V]
        TensorTrainMatrix(cores, 0, (-1, d+1))
    end

    function construct_hamiltonian(J::Matrix{Float64}, s::Int)
        d  = size(J, 1)
        nk = s + 1
        n  = nk .* ones(Int, d)
        Sx = zeros(ComplexF64, nk, nk)
        Sy = zeros(ComplexF64, nk, nk)
        Sz = zeros(ComplexF64, nk, nk)
        
        spin_mat!(s, Sx, Sy, Sz)
        H = ttm_zeros(d, nk .* n; T=ComplexF64)

        vecid = Matrix{ComplexF64}(I, nk, nk)
        V = [copy(vecid) for _ in 1:d]

        for i in 1:size(J, 1), j in 1:size(J, 2)
            if J[i, j] == 0.0
                continue
            end
            
            (i != j || J[i, i] <= 0) || throw(ArgumentError("diagonal of J must be <= 0")) 

            V[i] .= J[i, j] .* Sz
            V[j] .= Sz
            cores = [reshape(copy(v), 1, nk^2, 1) for v in V]
            H = H + TensorTrainMatrix(cores, 0, (-1, d+1))
           
            if i == j
                continue
            end
     
            V[i] .= J[i, j] .* Sy
            V[j] .= Sy
            cores = [reshape(copy(v), 1, nk^2, 1) for v in V]
            H = H + TensorTrainMatrix(cores, 0, (-1, d+1))

            V[i] .= J[i, j] .* Sx
            V[j] .= Sx
            cores = [reshape(copy(v), 1, nk^2, 1) for v in V]
            H = H + TensorTrainMatrix(cores, 0, (-1, d+1))

            V[i] .= vecid
            V[j] .= vecid
        end
        compress!(H, 1e-10)
        H
    end
end
