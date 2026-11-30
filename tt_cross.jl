module TensorTrainModule
    using LinearAlgebra
    import Base: +, -, *
    import LinearAlgebra: dot

    export Tensor
    export DenseTensor, FuncTensor
    export construct!, calc_idx!

    export somp!, maxvol
    export TensorTrain
    export orthogonalize!, compress!
    export vectorize!, check_ortho
    export get_head!, get_tail!, get_interface
    export frobnorm, frobnorm!, isortho
    export tt_ones, mltind2vec!, vec2mltind

    export TensorTrainMatrix
    export construct_laplace, get_matrix!
    export get_unitary_rk1, get_diagonal
    export gen_through_svd, rand_sym_mat, eye
    export ttm_zeros


    function mltind2vec!(d::Int, n::Vector{Int}, idx::Vector{Int}, mltind::Int)
        mltind -= 1
        for j in d:-1:1
            idx[j]  = mltind % n[j] + 1
            mltind ÷= n[j]
        end
    end
    
    function vec2mltind(d::Int, n::Vector{Int}, idx::Vector{Int})
        mltind = idx[1]
        for s in 2:d
            mltind -= 1
            mltind *= n[s]
            mltind += idx[s]
        end
        mltind
    end

    function add2front(a::Vector{Int}, b::Vector{Vector{Int}})
        [[a[i]; b[j]] for i in eachindex(a) for j in eachindex(b)]    
    end

    function add2back(b::Vector{Vector{Int}}, a::Vector{Int})
        [[b[i] ; a[j]] for i in eachindex(b) for j in eachindex(a)]
    end
	
    mutable struct FuncTensor{T <: Number}       
        d:: Int
        n:: Vector{Int}
        f:: Function    # Vector{Int} -> T
        T:: Type{<:Number}
        
        function FuncTensor(n::Vector{Int}, f::Function, T::Type{<:Number})
            new{T}(length(n), n, f, T)
        end
    end

    function construct!(X::FuncTensor{T}, vec::Vector{T}) where T <: Number
        @assert length(vec) == prod(X.n)
        idx = zeros(Int, X.d)
        for i in 1:length(vec)
            mltind2vec!(X.d, X.n, idx, i)
            vec[i] = X.f(idx) 
        end
    end

    function calc_idx!(X::FuncTensor{T}, idx::Vector{Vector{Int}}, vec::Vector{T}) where T <: Number
        @assert length(idx) == length(vec)
        vec .= X.f.(idx)
    end


    mutable struct DenseTensor{T <: Number}
        d   :: Int
        n   :: Vector{Int}
        data:: Vector{T}

        function DenseTensor(n::Vector{Int}, X::Vector{T}) where T<:Number
            new{T}(length(n), n, X)
        end
    end

    function construct!(X::DenseTensor{T}, vec::Vector{T}) where T<:Number
        @assert length(vec) == length(X.data)
        vec .= X.data
    end

    function calc_idx!(X::DenseTensor, idx::Vector{Vector{Int}}, vec::Vector{T}) where T<:Number
        @assert length(idx) == length(vec)
        linearize(ind::Vector{Int}) = vec2mltind(X.d, X.n, ind)
        vec .= X.data[f.(idx)] 
    end

    Tensor{T} = Union{DenseTensor{T}, FuncTensor{T}} where T<:Number   

    function somp!(M::AbstractMatrix{T}, B::Matrix{T}, Z::Matrix{T}; epsilon=1e-5) where T <: Number
        @assert size(M)    == size(B)
        @assert size(Z, 2) == size(B, 2)
        @assert size(Z, 1) == size(M, 1)        
        divnum(x) = (abs(x) < 1e5 * eps(Float64) ? 0.0 : 1.0/x)

        A = copy(M)

        idx::Vector{Int} = []
        W    = zeros(T, size(A, 1), size(A, 1)) 
        S    = zeros(T, size(A, 1), size(A, 1))
        C    = zeros(T, size(A, 2), min(size(A, 1), size(B, 2))) 
      
        coor = zeros(T, size(A, 2) - 1, 1)
        v    = zeros(T, 1, size(A, 2)) 
        coef = zeros(T, 1, size(C, 2))
        Y    = zeros(T, size(A, 2), min(size(A, 1), size(B, 2)))
        D    = Diagonal(divnum.(norm.(eachcol(A)))) 


        F    = lq!(B)
        L    = Matrix{T}(F.L)  
        nrm  = norm(L)
        k = 1
        
        C   .= D * (A' * L)
        while k <= size(A, 1) && norm(L) > epsilon * nrm
            ind = argmax(abs.(C))
            
            clnrm = norm(A[:, ind[1]])
            if clnrm < 1e5 * eps(Float64) 
                break 
            end
            push!(idx, ind[1]) 
          
            W[:, k]    .= A[:, ind[1]] ./ clnrm
            S[:, k]    .= M[:, ind[1]]
            coef[1, :] .= C[ind[1], :]
            v          .= W[:, k]' * A

            N         = Diagonal(norm.(eachcol(A)))
            C        .= N   * C
            C       .-= v' * (W[:, k]' * L)
            
            L       .-= W[:, k] * coef
            A       .-= W[:, k] * v
            D       .= Diagonal(divnum.(norm.(eachcol(A))))
            C       .=  D * C
           
            Y[k, :] .+= coef[1, :] ./ clnrm
            k += 1
        end 
        
        R   = UpperTriangular{T}(qr(S).R)
        R  .= Diagonal(conj.(sign.(diag(R)))) * R
        
        for s in 2:length(idx)
            coor[1:s-1, :] .= R[1:s-1,1:s-1] \ (W[:, 1:s-1]' * S[:, s]) 
            Y[1:s-1, :]   .-= coor[1:s-1, :] * transpose(Y[s, :])
        end
     
        r          = length(idx)
        Z[1:r, :] .= Y[1:r, :] * F.Q 
        idx
    end

    function maxvol(Q::AbstractMatrix{T}; epsilon=1e-9) where T <: Number
        @assert size(Q, 1) >= size(Q, 2)
        r = size(Q, 2)

        if r == 1
            return [argmax(abs.(Q))[1]]
        end

        F         = lu(Q, RowMaximum())
        idx       = F.p[1:r] 
        C         = (Q / F.U) / F.L[1:r, :]

        ind       = argmax(abs.(C))
        v         = zeros(T, size(C, 1))

        while abs(C[ind]) > 1.0 + epsilon
            idx[ind[2]] = ind[1] 
            
            v   .=  C[:, ind[2]] ./ C[ind]
            C  .-= v * transpose(C[ind[1], :])
            C[:, ind[2]] .+= v
            ind  = argmax(abs.(C))  
        end
        idx
    end


    mutable struct TensorTrain{T <: Number}
        d::Int
        n::Vector{Int}
        r::Vector{Int}
        U::Vector{Array{T, 3}}
        E::Int
        orthmode::Tuple{Int, Int}

        function cross_J(X::TensorTrain{T}) where T<:Number 
            J::Vector{Vector{Int}} = [1:X.n[end]]
            
            B = Diagonal([1.0]) 
            for k in X.d:-1:2
                C   = reshape(X.U[k], :, X.r[k+1]) * B  
                M   = reshape(C, X.r[k], :)
                mxvl_idx = maxvol(transpose(M))
                B = M[:, mxvl_idx]

                J[end]   = J[end][mxvl_idx]
                if k > 2 
                    push!(J, reshape([i + (j - 1) * X.n[k - 1] 
                                for i in 1:X.n[k - 1], j in mxvl_idx], :))
                end
            end
            reverse(J)
        end

        function cross_K(X::TensorTrain{T}) where T<:Number
            K::Vector{Vector{Int}} = [1:X.n[1]]
            
            B = Diagonal([1.0]) 
            for k in 1:X.d-1
                C        = B * reshape(X.U[k], X.r[k], :)
                M        = reshape(C, :, X.r[k + 1])
                mxvl_idx = maxvol(M)
                B   = M[mxvl_idx, :]
                K[end]   = K[end][mxvl_idx]
                if k + 1 < X.d
                    push!(K, reshape([j + (i - 1) * X.n[k + 1] 
                                for i in K[end], j in 1:X.n[k + 1]], :))
                end
            end 
            K
        end
        
        function tt_cross_left(A::Vector{T}, n::Vector{Int}, J::Vector{Vector{Int}}, 
                        P::TensorTrain{T}, epsilon::Float64; first_iter = false) where T<:Number

            d = length(n)
            Phi::Vector{Array{T, 3}} = []
            Ind::Vector{Int} = 1:n[1]
            r  ::Vector{Int} = ones(Int, d + 1)

            # INIT
            B   = reshape(A, n[1], :)[:, J[1]]

            W   = copy(reshape(P.U[1], n[1], :))
            if !first_iter
                B = [B (norm(B) / norm(W)) .* W]
            end

            M         = copy(B)
            E::Int    = 0
            fctr::Int = 0
            for s in 1:d-1
                Z        = zeros(T, size(M, 2), size(M, 1))
                somp_idx = somp!(M', permutedims(B), Z; epsilon=epsilon / (sqrt(2) * (d - 1)))
                rk  = length(somp_idx)
                r[s+1] = rk
                F   = qr(Z[1:rk, :]')
                Q   = Matrix{T}(F.Q) 
                push!(Phi, reshape(Q, :, n[s], rk))
                idx    = Ind[somp_idx] 

                if (s+1) < d
                                        
                    Ind  = reshape([j + (i - 1) * n[s + 1] for i in idx, j in 1:n[s+1]], :)



                    C    = reshape(A, prod(n[1:s]), n[s + 1], :)[idx, :, J[s + 1]]
                    # ijk
                    # IndJ[s+1]


                    M    = reshape(C, rk * n[s + 1], : )
                    fctr = ceil(log(2, norm(F.R)))
                    B    = reshape(F.R * reshape(C, rk, :) ./ 2.0^fctr, rk * n[s + 1], :)
                    E   += fctr

                    if !first_iter
                        NV  = (Q' * W) * reshape(P.U[s + 1], size(W, 2), :)
                        W  = copy(reshape(NV, :, P.r[s + 2]))
                        NV = reshape(F.R \ NV, :, P.r[s + 2])

                        M   = [M ((norm(M) / norm(NV)) .* NV)]
                        B   = [B ((norm(B) / norm(W))  .* W )]
                    end
                else 
                    fctr  = ceil(log(2, norm(F.R)))
                    push!(Phi, reshape(F.R * reshape(A, :, n[d])[idx, :] ./ 2.0^fctr, :, n[d], 1))
                    E    += fctr
                end
            end
 function TensorTrainMatrix(V::Vector{Array{T, 3}}, E::Int, orthomode::Tuple{Int, Int}) where T<:Number
            X = TensorTrain(V, E, orthomode)
            new{T}(X.d, Int.(sqrt.(X.n)), X.r, X.E, X)
        end
            fctr     = ceil(log(2, norm(Phi[d])))
            Phi[d] ./= 2.0^fctr
            E       += fctr
            new{T}(d, n, r, Phi, E, (d, d))
        end


        function tt_cross_right(A::Vector{T}, n::Vector{Int}, K::Vector{Vector{Int}}, 
                        P::TensorTrain{T}, epsilon::Float64; use_history=false) where T<:Number


            d = length(n)
            Psi::Vector{Array{T, 3}} = []
            Ind::Vector{Int}         = 1:n[end]
            r  ::Vector{Int}         = ones(Int, d + 1)
            E    ::Int = 0
            fctr ::Int = 0
           
            W   = copy(reshape(P.U[d], :, n[d]))
            B   = reshape(A, :, n[d])[K[d - 1], :]
            if use_history 
                B   = [B ; (norm(B) / norm(W)) .* W]
            end
            M   = copy(B)


            for s in d-1:-1:1
                Z        = zeros(T, size(M, 1), size(M, 2))
                somp_idx = somp!(M, B, Z; epsilon=epsilon / (sqrt(2) * (d - 1)))
                rk       = length(somp_idx)
                r[s+1]   = rk 
                F        = lq(Z[1:rk, :])
                Q        = Matrix{T}(F.Q)
                push!(Psi, reshape(Q, rk, n[s + 1], :))
                idx      = Ind[somp_idx]
                fctr     = ceil(log(2, norm(F.L)))       
            
                
                if s > 1

                    Ind = reshape([i + (j - 1) * n[s] for i in 1:n[s], j in idx], :)

                    C    = reshape(A, :, n[s], prod(n[s+1:d]))[K[s - 1], :, idx]
                    M    = reshape(C, :, n[s] * rk)
                    B    = reshape(reshape(C, :, rk) * F.L ./ 2.0^fctr, :, rk * n[s])           
                    E   += fctr
                                        

                    if use_history  
                        NV  = reshape(P.U[s], :, size(W, 1)) * (W * Q')
                        W   = copy(reshape(NV, P.r[s], :))
                        NV  = reshape(NV / F.L, P.r[s], :)

                        M   = [M ; (norm(M) / norm(NV)) .* NV]
                        B   = [B ; (norm(B) / norm(W))  .* W ]
                    end
                else
                    push!(Psi, reshape(reshape(A, n[1], :)[:, idx] * F.L ./ 2.0^fctr, 1, n[1], :))
                    E += fctr
                end
            end

            fctr  = ceil(log(2, norm(Psi[d])))
            Psi[d] ./= 2.0^fctr
            E    += fctr

            new{T}(d, n, r, reverse(Psi), E, (1, 1))
        end

        """
        function tt_cross_iter(A::Vector{T}, n::Vector{Int}, J::Vector{Vector{Int}}, 
                        P::TensorTrain{T}, epsilon::Float64; first_iter=true, use_history=false) where T<:Number

            TL       = tt_cross_left(A, n, J, P, epsilon; first_iter=first_iter) 
            tt_cross_right(A, n, cross_K(TL), TL, epsilon; use_history=use_history)
        end
        """

        # O(dnr^3) tt-cross
        function tt_cross(X::Tensor{T}, epsilon::Float64; str_rk=2) where T<:Number
            d      = X.d
            n      = X.n
            A      = zeros(T, prod(X.n))            
            construct!(X, A)
            cmprs_rk = 5

 
            r      = str_rk * ones(Int, length(n) + 1)
            r[1]   = 1
            r[end] = 1
            T2     = TensorTrain(d, n, r; T=T)
            J      = cross_J(T2)
            err    = 100
            iter   = 1  

            while err > epsilon
                T1  = tt_cross_left(A, n, J, T2, epsilon)
                K   = cross_K(T1)

                if iter != 1
                    D   = T1 - T2
                    compress!(D, frobnorm(T1) * epsilon; ranks=cmprs_rk*ones(Int, d-1))                
                    JK  = cross_K(D)        
                    for s in 1:d-1
                        append!(K[s], JK[s])
                        unique!(K[s])
                    end
                end

                T2  = tt_cross_right(A, n, K, T1, epsilon)     
                D   = T2 - T1
                compress!(D, frobnorm(T2) * epsilon; ranks=cmprs_rk*ones(Int, d-1))                
                JD  = cross_J(D)        
                J   = cross_J(T2)
                for s in 1:d-1
                    append!(J[s], JD[s])
                    unique!(J[s])
                end
                err   = frobnorm!(T1 - T2) / frobnorm(T2)
                iter += 1
                println("ERR : ", err)
            end
            
            """ 
            for s in 1:1 
                T2 = tt_cross_iter(A, n, J, T1, epsilon)
                D        = T2 - T1

                lstnrm = frobnorm(T2)

                compress!(D, -1 * ones(Int, d - 1), 1e-10)
                err = frobnorm(D) / (lstnrm)
                J        = cross_J(D)
                T1       = T2
                iter += 1
            end
        

            while err > 1e-3
                T2 = tt_cross_iter(A, n, J, T1, epsilon; first_iter=false, use_history=true)
                D        = T2 - T1
        
                lstnrm = frobnorm(T2)

                compress!(D, -1 * ones(Int, d - 1), 1e-10)
                err = frobnorm(D) / (lstnrm)
                J        = cross_J(D) 
                T1       = T2
                println(err)
                iter += 1 
            end 
            """
            T2, iter
        end

        #REDO
        function tt_svd(A::Vector{T}, n::Vector{Int}, epsilon::Float64) where T<:Number
            d = length(n)

            r = ones(Int, d + 1)
            E::Int = 0

            cureps = epsilon / sqrt(d - 1) 
            W::Vector{Array{T, 3}} = []
            for s in 1:d-1
                F = svd!(reshape(A, r[s]*n[s], :))
                if s == 1
                    E   = ceil(log(2, norm(F.S)))
                    F.S ./= 2^E 
                end
        
                l       = length(F.S)
                err     = 0.0
                while l > 1 && err + F.S[l]^2 <= cureps^2 
                    err += F.S[l]^2
                    l   -= 1
                end 
                
                push!(W, reshape(F.U[:, 1:l], r[s], n[s], l))
                r[s + 1] = l
                A = Diagonal(F.S[1:l]) * F.V[:, 1:l]'
                if s == d-1
                    push!(W, reshape(A, l, n[d], 1))
                end
            end

            new{T}(d, n, r, W, E, (d, d))
        end

        function TensorTrain(A::FuncTensor{T}, epsilon::Float64; str_rk=2) where T<:Number
                return tt_svd(A, epsilon)
            tt_cross(A, epsilon; str_rk=str_rk)
        end

        function TensorTrain(A::Vector{T}, n::Vector{Int}, epsilon::Float64) where T<:Number
            tt_svd(A, n, epsilon)
        end

        # tt_rand orthogonalized to  (1, 1)   
        function TensorTrain(d::Int, n::Vector{Int}, r::Vector{Int}; T::Type{<:Number}=Float64)
            @assert length(r) == d+1
            @assert r[1] == r[d + 1] == 1
            @assert length(n) == d


            U = [zeros(T, r[k], n[k], r[k + 1]) for k in 1:d]
            for k in d:-1:2
                B     = randn(T, r[k], n[k] * r[k + 1])
                U[k] .= reshape(Matrix{T}(lq!(B).Q), r[k], n[k], r[k + 1])
            end
            U[1]  .= randn(T, r[1], n[1], r[2])
            E      = ceil(log(2, norm(U[1])))
            U[1] ./= 2.0^E
            new{T}(d, copy(n), copy(r), U, E, (1, 1))    
        end
       
        # cores2tt + orthmode
        function TensorTrain(U::Vector{Array{T, 3}}, E::Int, orthmode::Tuple{Int, Int}) where T<:Number
            @assert orthmode[1] >= -1
            @assert orthmode[2] <= length(U) + 1
            @assert size(U[end], 3) == 1
            d = length(U)
            r = [size(U[k], 1) for k in 1:d]
            push!(r, 1)
        
            n = [size(U[k], 2) for k in 1:d]
            new{T}(d, n, r, copy(U), E, orthmode)
        end
    end

    # auxiliry

    function Base.getindex(X::TensorTrain{T}, k::Int) where T<:Number
        @assert abs(k) <= X.d
        @assert k != 0
        
        (k < 0 ? X.U[k + X.d + 1] : X.U[k]) 
    end

    function Base.setindex!(X::TensorTrain{T}, V::Array{T, 3}, k::Int) where T<:Number
        @assert abs(k) <= X.d
        @assert k != 0

        E = ceil(log(2, norm(V)))

        if k < 0 
            X.U[X.d + k + 1] = V ./ 2.0^E
        else
            X.U[k] = V ./ 2.0^E
        end
        X.E += E
    end

    # REDO
    function (X::TensorTrain{T})(mltind::Int) where T<:Number
        cart_idx = CartesianIndices(Tuple(X.n))[mltind]
        idx      = reverse([cart_idx.I...])
        println(idx)

        @assert idx[1] <= X.n[1]
        tmp = X.U[1][:, idx[1], :]
        for s in 2:X.d
            @assert idx[s] <= X.n[s]
            tmp *= X.U[s][:, idx[s], :]
        end
        2.0^X.E * tmp[1, 1]
    end



    # arithm


    function sub_add_op(A::TensorTrain{T}, B::TensorTrain{T}; sbtrct=false, write_a=false) where T<:Number
        @assert A.d == B.d 
        d = A.d
        V = [zeros(T, k > 1 ? A.r[k] + B.r[k] : 1, A.n[k], k < d ? A.r[k + 1] + B.r[k + 1] : 1) for k in 1:d]
        
        pwr   = (min(A.E, B.E) - max(A.E, B.E)) / (1.0 * d)
        fctrA = A.E >= B.E ? 1.0 : 2.0^pwr
        fctrB = B.E >= A.E ? 1.0 : 2.0^pwr


        @assert A.n[1] == B.n[1]
        n = A.n[1]
        
        V[1][:, :, 1:A.r[2]]     .=                          fctrA .* A.U[1]
        V[1][:, :, A.r[2]+1:end] .= ((sbtrct ? -1.0 : 1.0) * fctrB) .* B.U[1]
        
        for s in 2:d-1
            @assert A.n[s] == B.n[s]
            n        = A.n[s]
            Ar1, Ar2 = A.r[s], A.r[s + 1]
            Br1, Br2 = B.r[s], B.r[s + 1]
            V[s][1:Ar1, :, 1:Ar2]         .= fctrA .* A.U[s][:, :, :]
            V[s][Ar1+1:end, :, Ar2+1:end] .= fctrB .* B.U[s][:, :, :]
        end

        @assert A.n[d] == B.n[d]
        n = A.n[d]

        V[end][1:A.r[d], :, :]     .= fctrA .* A.U[d]
        V[end][A.r[d]+1:end, :, :] .= fctrB .* B.U[d]

        if !write_a
            return TensorTrain(V, max(A.E, B.E), (-1, d + 1))
        end
        A.U = V
        A.E = max(A.E, B.E)
        A.orthmode = (-1, d+1)
        A.n .= [size(V[s], 2) for s in 1:d]
        A.r[2:end - 1] .= [size(V[s], 3) for s in 1:d-1]
        A
    end

    function mul_by_scalar(A::TensorTrain{T}, a::T) where T<:Number
        fctr::Int = ceil(log(2, abs(a)))
        E::Int    = A.E + fctr
        alpha::T  = a / 2.0^fctr
        
        V      = copy(A.U)
    
        if isortho(A)
            V[A.orthmode[1]] .*= alpha
        else
            V[1]             .*= alpha
        end
        
        TensorTrain(V, E, A.orthmode)
    end

    function Base.:+(A::TensorTrain{T}, B::TensorTrain{T}) where T<:Number
        sub_add_op(A, B; sbtrct=false) 
    end

    function Base.:-(A::TensorTrain{T}, B::TensorTrain{T}) where T<:Number
        sub_add_op(A, B; sbtrct=true) 
    end

    function Base.:*(a::T, A::TensorTrain{T}) where T<:Number
        mul_by_scalar(A, a)  
    end

    function Base.:*(A::TensorTrain{T}, a::T) where T<:Number
        mul_by_scalar(A, a)
    end

    # A1(i1, a1) A2(a1, i2, a2) 
    # B1(i1, b1) B2(b1, i2, b2)

    # B1' * A1

    # O(dnr^3)
    function dot(A::TensorTrain{T}, B::TensorTrain{T}) where T<:Number
        @assert A.d == B.d
        d = A.d
    
        @assert B.n[1] == A.n[1]
        tmp = @views reshape(B.U[1], :, B.r[2])' * reshape(A.U[1], :, A.r[2])
        for s in 2:d
            @assert B.n[s] == A.n[s]
            M   = @views tmp * reshape(A.U[s], A.r[s], :)
            tmp = @views reshape(B.U[s], :, B.r[s+1])' * reshape(M, :, A.r[s+1]) 
        end
        2.0^(A.E + B.E) * tmp[1, 1]
    end

    # function Base.:+=(A::TensorTrain, B::TensorTrain)
    #     sub_add_op(A, B; sbtrct=false, write_a=true)
    # end

    # function Base.:-=(A::TensorTrain, B::TensorTrain)
    #     sub_add_op(A, B; sbtrct=true, write_a=true)
    # end
    # 

    # Ortho

    function get_head!(X::TensorTrain{T}, M::Matrix{T}) where T<:Number
        if X.orthmode[1] == 1
            M .= Diagonal([1.0])
            return
        end
        
        tmp = Diagonal(ones(T, X.n[1]))
        for k in 1:(X.orthmode[1] - 1)
            tmp = reshape(tmp * reshape(X.U[k], size(tmp, 2), :), :, X.r[k + 1])
        end
        M .= tmp
    end

    function get_tail!(X::TensorTrain{T}, M::Matrix{T}) where T<:Number
        if X.orthmode[2] == X.d
            M .= Diagonal([1.0])
            return
        end

        tmp = Diagonal(ones(T, X.n[X.d]))
        for k in X.d:-1:X.orthmode[2] + 1
            tmp = reshape(reshape(X.U[k], :, size(tmp, 1)) * tmp, X.r[k], :)
        end
        M  .= transpose(tmp)
    end

    function get_interface(X::TensorTrain{T}) where T<:Number
        @assert isortho(X)
        H = zeros(T, prod(X.n[1:X.orthmode[1]-1]), X.r[X.orthmode[1]])
        get_head!(X, H)

        Tail = zeros(T, prod(X.n[X.orthmode[2]+1:X.d]), X.r[X.orthmode[2] + 1])
        get_tail!(X, Tail)

        E = Diagonal(ones(T, prod(X.n[X.orthmode[1] : X.orthmode[2]])))
        kron(H, E, Tail)
    end

    function check_ortho(X::TensorTrain{T}) where T<:Number
        F = get_interface(X)
        norm(F' * F - I) / sqrt(size(F, 2))
    end

    function isortho(X::TensorTrain{T}) where T<:Number
        (X.orthmode != (-1, X.d + 1))
    end

    function orthogonalize!(X::TensorTrain{T}, k::Tuple{Int, Int}) where T <: Number
        @assert k[2] <= X.d
        @assert k[1] >= 1

        if X.orthmode == k
            return 
        end

        st = max(X.orthmode[1], 1)
        for l in st:(k[1] - 1)
            F        = @views qr!(reshape(X.U[l], :, X.r[l + 1]))
            p::Int   = ceil(log(2, norm(F.R)))
            X.E     += p
            X.U[l+1] = @views reshape(F.R * reshape(X.U[l + 1], X.r[l + 1], :) ./ 2.0^p, :, X.n[l + 1], X.r[l + 2])
            X.U[l]   = reshape(Matrix{T}(F.Q), X.r[l], X.n[l], :)
            X.r[l+1] = size(X.U[l], 3)
        end

        en = min(X.orthmode[2], X.d)
        for l in en:-1:k[2]+1
            F        = @views lq!(reshape(X.U[l], X.r[l], :))
            p::Int   = ceil(log(2, norm(F.L)))
            X.E     += p
            X.U[l-1] = @views reshape(reshape(X.U[l - 1], :, X.r[l]) * F.L ./ 2.0^p, X.r[l - 1], X.n[l - 1], :)
            X.U[l]   = reshape(Matrix{T}(F.Q), :, X.n[l], X.r[l + 1])
            X.r[l]   = size(X.U[l], 1)
        end

        X.orthmode = k
        nrm        = frobnorm(X)
        quat       = ceil(log(2, nrm))
        X.E       += quat
        X[k[1]]  ./= 2.0^quat
    end



    function tt_ones(d::Int, n::Vector{Int}; T::Type{<:Number}=Float64)
        @assert length(n) == d
        V = [ones(T, 1, n[s], 1) for s in 1:d]
        TensorTrain(V, 0, (-1, d+1))
    end
    
    function tt_zeros(d::Int, n::Vector{Int}; T::Type{<:Number}=Float64)
        @assert length(n) == d
        V = [zeros(T, 1, n[s], 1) for s in 1:d]
        TensorTrain(V, 0, (-1, d+1))
    end

    function compress_right!(X::TensorTrain{T}, k::Int, epsilon::Float64; rk=-1) where T<:Number
        @assert X.orthmode[1] == X.orthmode[2]
        @assert X.orthmode[1] == k

        cureps  = epsilon/sqrt(X.d - 1)
        U, S, V = svd!(reshape(X.U[k], :, X.r[k + 1]))
        
        l       = length(S)
        err     = 0.0
        while l > 1 && err + S[l]^2 <= cureps^2 
            err += S[l]^2
            l   -= 1
        end

        r  = (rk == -1 ? l : min(l, rk))
        M  = reshape(X.U[k+1], X.r[k+1], :)
        if X.r[k+1] != r
            X.U[k]   = zeros(T, X.r[k], X.n[k], r)
            X.U[k+1] = zeros(T, r, X.n[k+1], X.r[k+2])
        end
        X.U[k]   .= @views reshape(U[:, 1:r], X.r[k], X.n[k], r) 
        X.U[k+1] .= @views reshape(Diagonal(S[1 : r]) * (V[:, 1:r])' * M, r, X.n[k + 1], :)


        fctr::Int  = ceil(log(2, norm(X.U[k+1])))
        X.U[k+1] ./= 2.0^fctr
        X.E       += fctr

       
        X.orthmode = (k+1, k+1) 
        X.r[k+1]   = r
        err
    end

    function compress_left!(X::TensorTrain{T}, k::Int, epsilon::Float64; rk=-1) where T<:Number
        @assert X.orthmode[1] == X.orthmode[2]
        @assert X.orthmode[1] == k

        cureps  = epsilon / sqrt(X.d - 1)
        U, S, V = svd!(reshape(X.U[k], X.r[k], :))
        
        l       = length(S)
        err     = 0.0
        while l > 1 && err + S[l]^2 <= cureps^2
            err += S[l]^2
            l   -= 1
        end

        r        = (rk == -1 ? l : min(l, rk))
        M        = reshape(X.U[k-1], :, X.r[k])
        if X.r[k] != r
            X.U[k]   = zeros(T, r, X.n[k], X.r[k+1])
            X.U[k-1] = zeros(T, X.r[k-1], X.n[k-1], r)
        end
        X.U[k]   .= @views reshape(Matrix(V[:, 1:r]'), :, X.n[k], X.r[k + 1]) 
        X.U[k-1] .= @views reshape(M * U[:, 1:r] * Diagonal(S[1 : r]), X.r[k-1], X.n[k-1], :)

        fctr::Int  = ceil(log(2, norm(X.U[k-1])))
        X.U[k-1] ./= 2.0^fctr
        X.E       += fctr  
        
        X.r[k]   = r
        X.orthmode = (k-1, k-1)
        err
    end


    function compress!(X::TensorTrain{T}, error::Float64; ranks=[-1], restore_ortho=false) where T<:Number
        if ranks[1] != -1
            @assert length(ranks) == X.d-1
        end

        ind = X.d
        prevortho = X.orthmode
        if isortho(X)
            ind = X.orthmode[2] - 1 > X.d - X.orthmode[1] ? X.d : 1
        end

        if ind != X.orthmode[1] || ind != X.orthmode[2]
            orthogonalize!(X, (ind, ind))
        end

        total_error = 0.0
        if ind == 1
            for k in 1:X.d - 1
                rk = ranks[1] == -1 ? -1 : ranks[k]
                total_error += compress_right!(X, k, error; rk=rk)
            end
        else
            for k in X.d:-1:2
                rk = ranks[1] == -1 ? -1 : ranks[k-1]
                total_error += compress_left!(X, k, error; rk=rk)
            end
        end
        if restore_ortho
            orthogonalize!(X, prevortho)
        end
        sqrt(total_error)
    end

    # REDO MANY ORTHO 
    function frobnorm(X::TensorTrain{T}) where T <: Number
        @assert isortho(X)
        if X.orthmode[1] == X.orthmode[2]
            return (2.0^X.E) * LinearAlgebra.norm(X.U[X.orthmode[1]])
        else
            tmp = reshape(X.U[X.orthmode[1]], :, X.r[X.orthmode[1] + 1])
            for s in X.orthmode[1] + 1: X.orthmode[2]
                tmp = tmp * reshape(X.U[s], size(tmp, 2), :) 
                tmp = reshape(tmp, :, X.r[s + 1])
            end
            return (2.0^X.E) * LinearAlgebra.norm(tmp)
        end      
    end

    function frobnorm!(X::TensorTrain{T}) where T <: Number
        orthogonalize!(X, (1, 1))
        frobnorm(X)
    end

    function vectorize!(X::TensorTrain{T}, res::Vector{T}) where T<:Number
        @assert length(res) == prod(X.n)    
        tmp = reshape(X.U[1], :, X.r[2])
        for k in 2:X.d
            tmp = reshape(tmp * reshape(X.U[k], size(tmp, 2), :), :, X.r[k + 1])
        end
        res .= 2.0^X.E .* reshape(tmp, :)
    end

    function slownorm(X::TensorTrain{T}) where T<:Number
        x = zeros(T, prod(X.n))
        vectorize!(X, x)
        norm(x)
    end





	
	
	
    
	
	
    mutable struct TensorTrainMatrix{T <: Number}
        d::Int
        m::Vector{Int}
        r::Vector{Int}
        E::Int
        X::TensorTrain{T}
        
        function TensorTrainMatrix(f::FuncTensor{T}, epsilon::Float64) where T<:Number
            X = TensorTrain(f, epsilon)
            new{T}(f.d, Int.(sqrt.(f.n)), X.r, X)
        end

        function TensorTrainMatrix(data::Vector{T}, n::Vector{Int}, epsilon::Float64) where T<:Number
            X = TensorTrain(data, n, epsilon)
            new{T}(length(n), Int.(sqrt.(n)), X.r, X.E, X)
        end


        function TensorTrainMatrix(X::TensorTrain{T}) where T <: Number
            new{T}(X.d, Int.(sqrt.(X.n)), X.r, X.E, X)
        end

        function TensorTrainMatrix(d::Int, m::Vector{Int}, r::Vector{Int}; T::Type{<:Number}=Float64)
            X = TensorTrain(d, m.^2, r; T=T)
            new{T}(d, copy(m), copy(r), X.E, X)
        end 

        function TensorTrainMatrix(V::Vector{Array{T, 3}}, E::Int, orthomode::Tuple{Int, Int}) where T<:Number
            X = TensorTrain(V, E, orthomode)
            new{T}(X.d, Int.(sqrt.(X.n)), X.r, X.E, X)
        end

        function TensorTrainMatrix(V::Vector{Array{T, 4}}, E::Int, orthomode::Tuple{Int, Int}) where T<:Number
            X = TensorTrain(
                    [reshape(v, size(v, 1), :, size(v, 4)) for v in V], E, orthomode
            )
            new{T}(X.d, Int.(sqrt.(X.n)), X.r, X.E, X)
        end

    end

    function Base.getindex(A::TensorTrainMatrix{T}, k::Int) where T<:Number
        @assert k <= A.d
        @assert k >= 0
        reshape(A.X.U[k], A.r[k], A.m[k], A.m[k], A.r[k+1]) 
    end

    function Base.:+(A::TensorTrainMatrix{T}, B::TensorTrainMatrix{T}) where T<:Number
        TensorTrainMatrix(A.X + B.X) 
    end

    function Base.:-(A::TensorTrainMatrix{T}, B::TensorTrainMatrix{T}) where T<:Number
        TensorTrainMatrix(A.X - B.X)
    end

    function Base.:*(A::TensorTrainMatrix{T}, alpha::T) where T<:Number
        TensorTrainMatrix(A.X * alpha)
    end

    function Base.:*(alpha::T, A::TensorTrainMatrix{T}) where T<:Number
        TensorTrainMatrix(A.X * alpha)
    end

    function Base.:*(A::TensorTrainMatrix{T}, x::TensorTrain{T}) where T<:Number 
        @assert x.d == A.d
        d = x.d
        r = [A.r[k] * x.r[k] for k in 1:d+1]
        n = [A.m[k] for k in 1:d] 
        V = [zeros(T, r[k], n[k], r[k + 1]) for k in 1:d]        


        for s in 1:d
            @assert A.m[s] == x.n[s]
            for i in 1:n[s], j in 1:n[s]
                @views V[s][:, i, :] .+= kron(x.U[s][:, j, :], A[s][:, i, j, :]) 
            end
        end 

        TensorTrain(V, A.E + x.E, (-1, d+1))
    end

    function Base.:*(A::TensorTrainMatrix{T}, B::TensorTrainMatrix{T}) where T<:Number 
        @assert A.d == B.d
        d = A.d
        r = [A.r[k] * B.r[k] for k in 1:d+1]
        n = [A.m[k] for k in 1:d] 
        V = [zeros(T, r[k], n[k] * n[k], r[k + 1]) for k in 1:d]        


        for s in 1:d
            @assert A.m[s] == B.m[s]
            for i in 1:n[s], j in 1:n[s], k in 1:n[s]
                @views V[s][:, i + (j-1)*n[s], :] .+= kron(A[s][:, i, k, :], B[s][:, k, j, :])
            end
        end 
        TensorTrainMatrix(V, A.E + B.E, (-1, d+1))
    end

    function orthogonalize!(A::TensorTrainMatrix{T}, k::Tuple{Int, Int}) where T <: Number
        orthogonalize!(A.X, k)
        A.E = A.X.E
        A.r = A.X.r
    end

    function compress!(A::TensorTrainMatrix{T}, error::Float64; ranks=[-1], restore_ortho=false) where T<:Number
        err = compress!(A.X, error; ranks=ranks, restore_ortho=restore_ortho)
        A.E = A.X.E
        A.r = A.X.r
        return err
    end


    function get_matrix!(A::TensorTrainMatrix{T}, M::Matrix{T}) where T<:Number
        @assert size(M, 1) == prod(A.m)
        @assert size(M, 2) == prod(A.m)

        tmp  = reshape(A[1], :, A.r[2])
        curn = A.m[1]
        for s in 2:A.d
            tmp  *= reshape(A[s], size(tmp, 2), :)  
            tmp   = reshape(tmp, curn, curn, A.m[s], A.m[s], A.r[s+1])
            tmp   = permutedims(tmp, [1, 3, 2, 4, 5])
            curn *= A.m[s]
            tmp   = reshape(tmp, :, A.r[s + 1])
        end
        M .= 2.0^A.E .* reshape(tmp, size(M))
    end

    function eye(n::Vector{Int}; T::Type{<:Number}=Float64)
        V::Vector{Array{T, 3}} = [reshape( T(1.0) * I(n[k]), 1, n[k]^2, 1 ) for k in 1:length(n)]
        TensorTrainMatrix(V, 0, (-1, length(n)+1))
    end

    function construct_laplace(d::Int, n::Int; epsilon=1e-11, T::Type{<:Number}=Float64)
        D = Matrix{Float64}(SymTridiagonal(2.0 * ones(T, n), -ones(T,  n - 1)))
        E = Matrix{Float64}(Diagonal(ones(T, n)))
        
        D = reshape(D, 1, n*n, 1)
        E = reshape(E, 1, n*n, 1)

        V::Vector{Array{T, 3}} = [E for _ in 1:d]
        V[1]  =  D
        delta = TensorTrain(V, 0, (-1, d+1))

        for s in 2:d
             V[s - 1] = E
             V[s]     = D
             B = TensorTrain(V, 0, (-1, d+1))
             delta = delta + B 
        end
        compress!(delta, epsilon; ranks=4*ones(Int, d - 1))
        fctr = T(n^2)
        TensorTrainMatrix(delta * fctr)
    end

    function get_unitary_rk1(d::Int, n::Vector{Int}; T::Type{<:Number}=Float64)
        V = [zeros(T, 1, n[s]^2, 1) for s in 1:d]
        for s in 1:d
            B     = randn(T, n[s], n[s])
            V[s] .= @views reshape(Matrix(qr!(B).Q), 1, :, 1)
        end
        TensorTrainMatrix(V, 0, (1, 1))
    end
    

    function get_diagonal(f::FuncTensor{T}; epsilon=1e-8) where T<:Number
        data = zeros(T, prod(f.n))
        construct!(f, data)
        X  = TensorTrain(data, f.n, epsilon)
        V  = [zeros(T, X.r[k], X.n[k], X.n[k], X.r[k+1]) for k in 1:f.d]
        for s in 1:f.d, j in 1:f.n[s]
            @views V[s][:, j, j, :] .= X.U[s][:, j, :]
        end
        TensorTrainMatrix([reshape(V[s], X.r[s], :, X.r[s+1]) for s in 1:f.d], X.E, (-1, f.d+1))
    end
    
    function gen_through_svd(f::FuncTensor{T}; epsilon=1e-8) where T<:Number
        U = get_unitary_rk1(f.d, f.n; T=f.T)
        S = get_diagonal(f; epsilon=epsilon)
        V = get_unitary_rk1(f.d, f.n; T=f.T)
        U * S * V
    end


    function ttm_zeros(d::Int, m::Vector{Int}; T::Type{<:Number}=Float64)
        TensorTrainMatrix(tt_zeros(d, m; T=T))
    end

    function rand_sym_mat(f::FuncTensor{T}; epsilon=1e-8) where T<:Number
        U = get_unitary_rk1(f.d, f.n; T=f.T)
        # get Hermition
        V = copy(U.X.U)
        for s in 1:f.d
            V[s] .= reshape(reshape(V[s], f.n[s], f.n[s])', 1, :, 1)
        end
        Uh = TensorTrainMatrix(V, 0, (1, 1))
        S = get_diagonal(f; epsilon=epsilon)
        
        U * S * Uh
    end
end

#(z, Ax - b)
