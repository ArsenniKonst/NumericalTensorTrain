# Fixed standalone copy. Load instead of tt_cross.jl, in a fresh Julia session.
module TensorTrainModule
    using LinearAlgebra, Random
    # const FIXED_IMPLEMENTATION = true
    export tt_cross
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
    export add2front, add2back 

    export TensorTrainMatrix
    export construct_laplace, get_matrix!
    export get_unitary_rk1, get_diagonal
    export gen_through_svd, rand_sym_mat


    function mltind2vec!(n::Vector{Int}, idx::Vector{Int}, mltind::Int)
        mltind -= 1
        for j in 1:length(n)
            idx[j]  = mltind % n[j] + 1
            mltind ÷= n[j]
        end
    end
    
    function vec2mltind(n::Vector{Int}, idx::Vector{Int})
        length(idx) == d == length(n) || throw(DimensionMismatch("multi-index length"))
        linear = 1
        stride = 1
        for s in 1:d
            1 <= idx[s] <= n[s] || throw(BoundsError(n, idx))
            linear += (idx[s] - 1) * stride
            stride *= n[s]
        end
        linear
    end

    function add2front(a::Vector{Int}, b::Vector{Vector{Int}})
        [[a[i]; b[j]] for i in eachindex(a) for j in eachindex(b)]    
    end

    function add2back(b::Vector{Vector{Int}}, a::Vector{Int})
        [[b[i] ; a[j]] for i in eachindex(b) for j in eachindex(a)]
    end
	
    mutable struct FuncTensor{T<:Number, F}       
        d:: Int
        n:: Vector{Int}
        f:: F    # Vector{Int} -> T
        T:: Type{<:Number}
        
        function FuncTensor(n::Vector{Int}, f::F, T::Type{<:Number}) where F
            !isempty(n) && all(>(0), n) || throw(ArgumentError("positive mode sizes required"))
            new{T,F}(length(n), copy(n), f, T)
        end
    end

    function construct!(X::FuncTensor{T}, vec::Vector{T}) where T <: Number
        @assert length(vec) == prod(X.n)
        idx = zeros(Int, X.d)
        for i in 1:length(vec)
            mltind2vec!(X.n, idx, i)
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
            !isempty(n) && all(>(0), n) || throw(ArgumentError("positive mode sizes required"))
            length(X) == prod(n) || throw(DimensionMismatch("dense tensor length"))
            new{T}(length(n), copy(n), X)
        end
    end

    function construct!(X::DenseTensor{T}, vec::Vector{T}) where T<:Number
        @assert length(vec) == length(X.data)
        vec .= X.data
    end

    function calc_idx!(X::DenseTensor, idx::Vector{Vector{Int}}, vec::Vector{T}) where T<:Number
        @assert length(idx) == length(vec)
        linearize(ind::Vector{Int}) = vec2mltind(X.n, ind)
        vec .= X.data[linearize.(idx)] 
    end

    Tensor{T} = Union{DenseTensor{T}, FuncTensor{T}} where T<:Number   

    # Simultaneous orthogonal matching pursuit. Only selected columns are stored.
    function somp!(M::AbstractMatrix{T}, B::Matrix{T}, Z::Matrix{T}; epsilon=1e-5) where T<:Number
        size(M) == size(B) == size(Z) || throw(DimensionMismatch("SOMP shapes"))
        epsilon >= 0 || throw(ArgumentError("epsilon must be nonnegative"))
        fill!(Z, zero(T))
        D, residual = copy(M), copy(B)
        target = epsilon * norm(B)
        threshold = eps(real(float(one(T)))) * max(size(M)...) * norm(M)
        selected = Int[]
        Q = zeros(T, size(M, 1), 0)
        for _ in 1:min(size(M)...)
            norm(residual) <= target && break
            norms = [norm(c) for c in eachcol(D)]
            scores = [norms[j] > threshold ? norm(view(D, :, j)' * residual) / norms[j] : 0.0
                      for j in axes(D, 2)]
            j = argmax(scores)
            scores[j] == 0 && break
            q = copy(D[:, j])
            q -= Q * (Q' * q)
            q -= Q * (Q' * q)
            norm(q) > threshold || break
            q /= norm(q)
            push!(selected, j)
            Q = hcat(Q, q)
            D -= q * (q' * D)
            residual -= q * (q' * residual)
            D[:, j] .= 0
        end
        if !isempty(selected)
            Z[1:length(selected), :] .= M[:, selected] \ B
        end
        selected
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

        function tt_svd(A::Vector{T}, n::Vector{Int}, epsilon::Float64) where T<:Number
            epsilon >= 0 && isfinite(epsilon) || throw(ArgumentError("invalid tolerance"))
            !isempty(n) && all(>(0), n) || throw(ArgumentError("positive mode sizes required"))
            length(A) == prod(n) || throw(DimensionMismatch("tensor size"))
            d = length(n)
            nrmA = norm(A)
            E = pow2_exponent(nrmA)
            B = copy(A) ./ exp2(E)
            d == 1 && return new{T}(1, copy(n), [1,1], [reshape(B,1,n[1],1)], E, (1,1))

            tol = epsilon * nrmA / (sqrt(d-1) * exp2(E))
            r = ones(Int,d+1)
            U = Array{T,3}[]
            for k in 1:d-1
                F = svd(reshape(B, r[k]*n[k], :))
                rank = truncation_rank(F.S, tol)
                push!(U, reshape(F.U[:,1:rank], r[k], n[k], :))
                r[k+1] = rank
                B = Diagonal(F.S[1:rank]) * F.Vt[1:rank,:]
            end
            push!(U, reshape(B,r[d],n[d],1))
            new{T}(d, copy(n), r, U, E, (d,d))
        end

        function TensorTrain(A::Tensor{T}, epsilon::Real; str_rk=2, kwargs...) where T<:Number
            first(tt_cross(A, epsilon; str_rk=str_rk, kwargs...))
        end

        function TensorTrain(A::Tensor{T}, epsilon::Real, method::AbstractString; kwargs...) where T<:Number
            method == "cross" && return tt_cross(A, epsilon; kwargs...)
            method == "svd" || throw(ArgumentError("method must be cross or svd"))
            isempty(kwargs) || throw(ArgumentError("SVD accepts no cross-specific keywords"))
            data = zeros(T,prod(A.n))
            construct!(A,data)
            tt_svd(data,A.n,epsilon)
        end

        function TensorTrain(A::Vector{T}, n::Vector{Int}, epsilon::Real) where T<:Number
            tt_svd(A,n,epsilon)
        end

        # tt_rand orthogonalized to  (1, 1)   
        function TensorTrain(d::Int, n::Vector{Int}, r::Vector{Int}; T::Type{<:Number}=Float64, rng=Random.default_rng())
            length(r) == d + 1    || throw(ArgumentError("ranks quantity mismatch"))
            r[1] == r[d + 1] == 1 || throw(ArgumentError("ranks border conditions violated"))
            length(n) == d        || throw(ArgumentError("modes qiuantity mismatch"))

            all(>(0), n) && all(>(0), r) || throw(ArgumentError("positive sizes and ranks required"))

            for k in 1:d
                r[k] * n[k] >= r[k+1] || throw(ArgumentError("ranks are too high")) 
            end

            U = [zeros(T, r[k], n[k], r[k + 1]) for k in 1:d]
            for k in d:-1:2
                B     = randn(rng, T, r[k], n[k] * r[k + 1])
                U[k] .= reshape(Matrix{T}(lq!(B).Q), r[k], n[k], r[k + 1])
            end
            U[1]  .= randn(rng, T, r[1], n[1], r[2])
            E      = pow2_exponent(norm(U[1]))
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

        E = pow2_exponent(norm(V))

        if k < 0 
            X.U[X.d + k + 1] = V ./ 2.0^E
        else
            X.U[k] = V ./ 2.0^E
        end
        X.E += E
    end

    # REDO
    function (X::TensorTrain{T})(mltind::Int) where T<:Number
        idx = zeros(Int, X.d)
        mltind2vec!(X.n, idx, mltind)     
        # cart_idx = CartesianIndices(Tuple(X.n))[mltind]
        # idx      = collect(Tuple(cart_idx))

        @assert idx[1] <= X.n[1]
        tmp = X.U[1][:, idx[1], :]
        for s in 2:X.d
            idx[s] <= X.n[s] || throw(ErrorException("mltind claculated wrong"))
            tmp *= X.U[s][:, idx[s], :]
        end
        2.0^X.E * tmp[1, 1]
    end



    # arithm


    function sub_add_op(A::TensorTrain{T}, B::TensorTrain{T}; sbtrct=false, write_a=false) where T<:Number
        @assert A.d == B.d 
        d = A.d

        if d == 1
            E = max(A.E,B.E)
            core = exp2(A.E-E).*A[1] + (sbtrct ? -1 : 1)*exp2(B.E-E).*B[1]
            result = TensorTrain([core],E,(1,1))
            if write_a
                A.U, A.E, A.orthmode = result.U, result.E, result.orthmode
                return A
            end
            return result
        end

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
        fctr::Int = pow2_exponent(abs(a))
        E::Int    = A.E + fctr
        alpha::T  = a / 2.0^fctr
        
        V      = deepcopy(A.U)
    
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
        kron(Tail, E, H)
    end

    function check_ortho(X::TensorTrain{T}) where T<:Number
        F = get_interface(X)
        norm(F' * F - I) / sqrt(size(F, 2))
    end

    function isortho(X::TensorTrain{T}) where T<:Number
        (X.orthmode != (-1, X.d + 1))
    end

    function orthogonalize!(X::TensorTrain{T}, k::Tuple{Int,Int}) where T<:Number
        1 <= k[1] <= k[2] <= X.d || throw(ArgumentError("invalid orthogonality interval"))
        X.orthmode == k && return X
        for l in max(X.orthmode[1],1):k[1]-1
            F = qr(reshape(X.U[l],:,X.r[l+1]))
            R = Matrix(F.R)
            e = pow2_exponent(norm(R)); X.E += e
            X.U[l+1] = reshape((R./exp2(e))*reshape(X.U[l+1],X.r[l+1],:),:,X.n[l+1],X.r[l+2])
            X.U[l] = reshape(Matrix(F.Q),X.r[l],X.n[l],:)
            X.r[l+1] = size(X.U[l],3)
        end
        for l in min(X.orthmode[2],X.d):-1:k[2]+1
            F = lq(reshape(X.U[l],X.r[l],:))
            L = Matrix(F.L)
            e = pow2_exponent(norm(L)); X.E += e
            X.U[l-1] = reshape(reshape(X.U[l-1],:,X.r[l])*(L./exp2(e)),X.r[l-1],X.n[l-1],:)
            X.U[l] = reshape(Matrix(F.Q),:,X.n[l],X.r[l+1])
            X.r[l] = size(X.U[l],1)
        end
        X.orthmode = k
        X
    end

    function tt_ones(d::Int, n::Vector{Int}; T::Type{<:Number}=Float64)
        @assert length(n) == d
        V = [ones(T, 1, n[s], 1) for s in 1:d]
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


        fctr::Int  = pow2_exponent(norm(X.U[k+1]))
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

        fctr::Int  = pow2_exponent(norm(X.U[k-1]))
        X.U[k-1] ./= 2.0^fctr
        X.E       += fctr  
        
        X.r[k]   = r
        X.orthmode = (k-1, k-1)
        err
    end


    # Relative Frobenius tolerance; return the relative discarded-norm bound.
    function compress!(X::TensorTrain{T}, error::Real; ranks=[-1]) where T<:Number
        error >= 0 && isfinite(error) || throw(ArgumentError("invalid tolerance"))
        ranks == [-1] || (length(ranks) == X.d-1 && all(>(0),ranks)) || throw(ArgumentError("invalid rank caps"))
        orthogonalize!(X,(1,1))
        initial = norm(X.U[1])
        tolerance = error*initial/sqrt(max(1,X.d-1))
        discarded = 0.0
        for k in 1:X.d-1
            F = svd(reshape(X.U[k],:,X.r[k+1]))
            rank = truncation_rank(F.S,tolerance)
            ranks != [-1] && (rank=min(rank,ranks[k]))
            discarded += sum(abs2, F.S[rank+1:end])
            next = Diagonal(F.S[1:rank])*F.Vt[1:rank,:]*reshape(X.U[k+1],X.r[k+1],:)
            X.U[k] = reshape(F.U[:,1:rank],X.r[k],X.n[k],rank)
            X.U[k+1] = reshape(next,rank,X.n[k+1],X.r[k+2])
            X.r[k+1] = rank
        end
        e = pow2_exponent(norm(X.U[end]))
        X.U[end] ./= exp2(e); X.E += e
        X.orthmode = (X.d,X.d)
        initial == 0 ? 0.0 : sqrt(discarded)/initial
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
            new{T}(f.d, Int.(sqrt.(f.n)), X.r, X.E, X)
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
            new{T}(d, copy(m), copy(X.r), X.E, X)
        end 

        function TensorTrainMatrix(V::Vector{Array{T, 3}}, E::Int, orthomode::Tuple{Int, Int}) where T<:Number
            X = TensorTrain(V, E, orthomode)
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

    function construct_laplace(d::Int, n::Int; epsilon=1e-11, T::Type{<:Number}=Float64)
        d >= 1 && n >= 1 || throw(ArgumentError("positive dimensions required"))
        D = Matrix{T}(Tridiagonal(-ones(T,n-1),2 .* ones(T,n),-ones(T,n-1)))
        eye = Matrix{T}(I,n,n)
        d == 1 && return TensorTrainMatrix([reshape(T(n^2).*D,1,n*n,1)],0,(1,1))
        cores = Array{T,3}[]
        first = zeros(T,1,n*n,2); first[1,:,1]=vec(D); first[1,:,2]=vec(eye)
        push!(cores, first)
        for k in 2:d-1
            core=zeros(T,2,n*n,2)
            core[1,:,1]=vec(eye); core[2,:,1]=vec(D); core[2,:,2]=vec(eye)
            push!(cores,core)
        end
        last=zeros(T,2,n*n,1);last[1,:,1]=vec(eye);last[2,:,1]=vec(D)
        push!(cores,last)
        cores[1] .*= T(n^2)
        TensorTrainMatrix(cores,0,(-1,d+1))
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

    function rand_sym_mat(f::FuncTensor{T}; epsilon=1e-8) where T<:Number
        U = get_unitary_rk1(f.d, f.n; T=f.T)
        # get Hermition
        V = deepcopy(U.X.U)
        for s in 1:f.d
            V[s] .= reshape(reshape(V[s], f.n[s], f.n[s])', 1, :, 1)
        end
        Uh = TensorTrainMatrix(V, 0, (1, 1))
        S = get_diagonal(f; epsilon=epsilon)
        
        U * S * Uh
    end
    function cross_J(X::TensorTrain{T}) where T<:Number 
        J::Vector{Vector{Int}} = [1:X.n[end]]
        
        B = Diagonal(ones(T,1)) 
        for k in X.d:-1:2
            C   = reshape(X.U[k], :, X.r[k+1]) * B  
            M   = reshape(C, X.r[k], :)
            mxvl_idx = maxvol(transpose(M))
            B = M[:, mxvl_idx]

            J[end]   = J[end][mxvl_idx]
            if k > 2 
                push!(J, reshape([i + (j - 1) * X.n[k - 1] 
                            for i in 1:X.n[k - 1], j in J[end]], :))
            end
        end
        reverse(J)
    end

    function cross_K(X::TensorTrain{T}) where T<:Number
        K::Vector{Vector{Int}} = [1:X.n[1]]
        
        B = Diagonal(ones(T,1)) 
        for k in 1:X.d-1
            C        = B * reshape(X.U[k], X.r[k], :)
            M        = reshape(C, :, X.r[k + 1])
            mxvl_idx = maxvol(M)
            B   = M[mxvl_idx, :]
            K[end]   = K[end][mxvl_idx]
            if k + 1 < X.d
                push!(K, reshape([i + (j - 1) * prod(X.n[1:k]) 
                            for i in K[end], j in 1:X.n[k + 1]], :))
            end
        end 
        K
    end
    
    function tt_cross_left(A::AbstractVector{T}, n::Vector{Int}, J::Vector{Vector{Int}}, 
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
            somp_idx = somp!(M', Matrix(B'), Z; epsilon=epsilon / (sqrt(2) * (d - 1)))
            rk  = length(somp_idx)
            rk == 0 && return zero_tt(n, T)
            r[s+1] = rk
            F   = qr(Z[1:rk, :]')
            Q   = Matrix{T}(F.Q) 
            push!(Phi, reshape(Q, :, n[s], rk))
            idx    = Ind[somp_idx] 

            if (s+1) < d
                                    
                Ind  = reshape([i + (j - 1) * prod(n[1:s]) for i in idx, j in 1:n[s+1]], :)



                C    = reshape(A, prod(n[1:s]), n[s + 1], :)[idx, :, J[s + 1]]
                # ijk
                # IndJ[s+1]


                M    = reshape(C, rk * n[s + 1], : )
                fctr = pow2_exponent(norm(F.R))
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
                fctr  = pow2_exponent(norm(F.R))
                push!(Phi, reshape(F.R * reshape(A, :, n[d])[idx, :] ./ 2.0^fctr, :, n[d], 1))
                E    += fctr
            end
        end

        fctr     = pow2_exponent(norm(Phi[d]))
        Phi[d] ./= 2.0^fctr
        E       += fctr
        TensorTrain(Phi, E, (d, d))
    end


    function tt_cross_right(A::AbstractVector{T}, n::Vector{Int}, K::Vector{Vector{Int}}, 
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
            rk == 0 && return zero_tt(n, T)
            r[s+1]   = rk 
            F        = lq(Z[1:rk, :])
            Q        = Matrix{T}(F.Q)
            push!(Psi, reshape(Q, rk, n[s + 1], :))
            idx      = Ind[somp_idx]
            fctr     = pow2_exponent(norm(F.L))       
        
            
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

        fctr  = pow2_exponent(norm(Psi[d]))
        Psi[d] ./= 2.0^fctr
        E    += fctr

        TensorTrain(reverse(Psi), E, (1, 1))
    end


    pow2_exponent(x::Real) = iszero(x) ? 0 : ceil(Int, log2(x))

    function truncation_rank(S::Vector{Float64}, tol::Float64)
        r     = length(S)
        error = 0.0
        while r > 1 && error + abs2(S[r]) <= tol^2
            error += abs2(S[r])
            r -= 1
        end
        r
    end

    function zero_tt(n, ::Type{T}) where T
        cores = [fill(T(inv(sqrt(n[k]))),1,n[k],1) for k in eachindex(n)]
        fill!(cores[1],zero(T))
        TensorTrain(cores,0,(1,1))
    end

    # reshape/index operations in the cross sweeps sample this vector lazily.
    struct TensorSamples{T,X} <: AbstractVector{T}
        tensor::X
        cache::Dict{Int,T}
    end
    TensorSamples(X::Tensor{T}) where T = TensorSamples{T,typeof(X)}(X,Dict{Int,T}())
    Base.size(A::TensorSamples) = (prod(A.tensor.n),)
    Base.IndexStyle(::Type{<:TensorSamples}) = IndexLinear()
    function Base.getindex(A::TensorSamples{T}, i::Int) where T
        @boundscheck checkbounds(A,i)
        get!(A.cache,i) do
            if A.tensor isa DenseTensor
                A.tensor.data[i]
            else
                idx=zeros(Int,A.tensor.d)
                mltind2vec!(A.tensor.n,idx,i)
                T(A.tensor.f(idx))
            end
        end
    end

    function add_cross_indices!(sets, indices, n; suffix)
        for k in 1:length(n)-1
            stride=prod(n[1:k])
            for index in indices
                push!(sets[k], suffix ? (index-1) ÷ stride + 1 : (index-1) % stride + 1)
            end
            unique!(sets[k])
        end
        sets
    end

    """
        tt_cross(X, epsilon; str_rk=2, maxiter=30, validation_limit=100_000,
                 validation_samples=256, rng=Random.default_rng()) -> (tt, sweeps)

    Adaptive cross approximation with cached entry sampling. `epsilon` is a
    relative Frobenius tolerance. Up to `validation_limit` entries, convergence
    is checked against the entire tensor. Above that limit it is checked on
    an expanding random validation set, which is an estimate, not a global
    error guarantee for arbitrary black-box tensors. Failure to meet the
    validation tolerance within `maxiter` sweeps throws an error.
    """
    function tt_cross(X::Tensor{T}, epsilon::Real; str_rk=2, maxiter=30,
                      validation_limit=100_000, validation_samples=256,
                      rng=Random.default_rng()) where T<:Number
        0 < epsilon < 1 || throw(ArgumentError("epsilon must lie in (0,1)"))
        str_rk >= 1 && maxiter >= 1 || throw(ArgumentError("positive rank and iteration limit required"))
        validation_limit >= 0 && validation_samples >= 1 || throw(ArgumentError("invalid validation settings"))
        n, d = copy(X.n), X.d
        samples=TensorSamples(X)
        N=length(samples)
        if d == 1
            return TensorTrain(collect(samples),n,epsilon), 0
        end
        exhaustive=N <= validation_limit
        indices=exhaustive ? collect(1:N) : unique(rand(rng,1:N,min(N,validation_samples)))
        values=samples[indices]
        # An all-zero validation set in sampled mode only establishes sampled zero.
        if iszero(norm(values))
            return zero_tt(n,T),0
        end
        ranks = [Int(min(str_rk,prod(big.(n[1:k-1])),prod(big.(n[k:end])))) for k in 1:d+1]
        guess=TensorTrain(d,n,ranks;T=T,rng=rng)
        J=cross_J(guess)
        count=min(max(2,str_rk),length(indices))
        worst=indices[partialsortperm(abs.(values),1:count;rev=true)]
        add_cross_indices!(J,worst,n;suffix=true)
        relative=Inf
        for iteration in 1:maxiter
            left=tt_cross_left(samples,n,J,guess,Float64(epsilon)/10;first_iter=true)
            K=cross_K(left)
            add_cross_indices!(K,worst,n;suffix=false)
            guess=tt_cross_right(samples,n,K,left,Float64(epsilon)/10)
            if !exhaustive
                append!(indices,rand(rng,1:N,min(N,validation_samples)))
                unique!(indices)
                values=samples[indices]
            end
            errors=abs.([guess(i) for i in indices] .- values)
            relative=norm(errors)/norm(values)
            relative <= epsilon && return guess,iteration
            count=min(max(2,str_rk),length(indices))
            worst=indices[partialsortperm(errors,1:count;rev=true)]
            J=cross_J(guess)
            add_cross_indices!(J,worst,n;suffix=true)
        end
        error("TT-cross did not converge in $maxiter sweeps (validation relative error=$relative)")
    end

end
