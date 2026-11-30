module ALSToolsModule
    using LinearAlgebra

    export kronbyvec!, kronbyvec_slow!
    export vecbykron!, vecbykron_slow!
    export compress_right!, compress_left!

    # \overline{X_s}[i_k] x A_s[i_k, j_k] x X[j_k]
    # dr^4 * n^2


    # (A x B x C) v 
    # (C * reshape(V, 3, :)) * B' 
    # A(i_1, j_1)B(i_2, j_2)C(i_3, j_3) v(j_1, j_2, j_3)
    # reshape(C * reshape(V', n_3, :), n_1, n_2) * B'
    function kronbyvec!(Z::Array{T, 3}, X::Array{T, 3}, A::Array{T, 4}, 
            V::Array{T, 3}, res::Array{T, 3}) where T <:Number

        fill!(res, zero(T))
        za, zb = size(Z, 1), size(Z, 3)
        ra, rb = size(X, 1), size(X, 3)
        Ra, Rb = size(A, 1), size(A, 4)

        @assert size(V)   == (Rb, zb, rb)
        @assert size(res) == (Ra, za, ra)

        tmp1 = zeros(T, Ra, rb * zb)
        tmp2 = zeros(T, za, Ra * rb)
        tmp3 = zeros(T, ra, za * Ra)

        for i in 1:size(X, 2), j in 1:size(X, 2)
            tmp1 .= @views A[:, i, j, :]     * reshape(V,     Rb, :) # r^4
            tmp2 .= @views conj.(Z[:, i, :]) * reshape(transpose(tmp1), zb, :) # r^4a
            tmp3 .= @views X[:, j, :]        * reshape(transpose(tmp2), rb, :) # r^4
            res .+= @views reshape(transpose(tmp3), Ra, za, ra)
        end
    end


    function kronbyvec!(Z::Array{T, 3}, A::Array{T, 3}, V::Matrix{T}, res::Matrix{T}) where T<:Number
        # Z[a, i, b] x A[c, i, d] * V(d, b)
        fill!(res, zero(T))
        tmp1 = zeros(T, size(A, 1), size(V, 2))
        tmp2 = zeros(T, size(Z, 1), size(A, 1)) 
        for i in 1:size(Z, 2)
            # cd db -> cb
            # ab bc -> ac 
            # ca
            tmp1 .= @views A[:, i, :] * V
            tmp2 .= @views conj.(Z[:, i, :]) * transpose(tmp1)
            res .+= @views transpose(tmp2)
        end 
    end


    function kronbyvec_slow!(Z::Array{T, 3}, X::Array{T, 3}, A::Array{T, 4}, 
            V::Array{T, 3}, res::Array{T, 3}) where T <: Number
        for i in 1:size(X, 2), j in 1:size(X, 2)
            W     = permutedims(V, [2, 1, 3])
            res .+= permutedims(reshape(kron(X[:, j, :], A[:, i, j, :], conj.(Z[:, i, :])) * reshape(W, :), size(res, 2), size(res, 1), size(res, 3)), [2, 1, 3])
        end
    end
        
    function vecbykron!(Z::Array{T, 3}, X::Array{T, 3}, A::Array{T, 4}, 
            V::Array{T, 3}, res::Array{T, 3}) where T <: Number

        fill!(res, zero(T))
        za, zb = size(Z, 1), size(Z, 3)
        ra, rb = size(X, 1), size(X, 3)
        Ra, Rb = size(A, 1), size(A, 4)

        @assert size(V)   == (za, ra, Ra)
        @assert size(res) == (zb, rb, Rb)


        tmp1 = zeros(T, ra * za, Rb)
        tmp2 = zeros(T, za * Rb, rb)
        tmp3 = zeros(T, Rb * rb, zb)

        for i in 1:size(X, 2), j in 1:size(X, 2)
            tmp1 .= @views reshape(V,     :, Ra) * A[:, i, j, :] # r^4
            tmp2 .= @views reshape(transpose(tmp1), :, ra) * X[:, j, :]    # r^4
            tmp3 .= @views reshape(transpose(tmp2), :, za) * conj.(Z[:, i, :])   # r^4
            res .+= @views reshape(transpose(tmp3), zb, rb, Rb)
        end
    end

    function vecbykron!(Z::Array{T, 3}, A::Array{T, 3}, V::Matrix{T}, res::Matrix{T}) where T<:Number
        # v(a, c) * Z[a, i, b] x A[c, i, d]
        fill!(res, zero(T))
        tmp1 = zeros(T, size(V, 1), size(A, 3))
        tmp2 = zeros(T, size(A, 3), size(Z, 3)) 
        for i in 1:size(Z, 2)
            # ac cd -> ad
            # da ab -> db
            # bd
            tmp1 .= @views V               * A[:, i, :]
            tmp2 .= @views transpose(tmp1) * conj.(Z[:, i, :])
            res .+= @views transpose(tmp2)
        end 
    end

    # function vecbykron_slow!(Z::Array{Float64, 3}, A::Array{Float64, 3}, V::Matrix{Float64}, res::Matrix{Float64})
    #     for i in 1
    # end

    function vecbykron_slow!(Z::Array{T, 3}, X::Array{T, 3}, A::Array{T, 4}, V::Array{T, 3}, res::Array{T, 3}) where T <: Number
        for i in 1:size(X, 2), j in 1:size(X, 2)
            W     = permutedims(V, [1, 3, 2]) 
            res .+= permutedims(reshape(transpose(reshape(W, :)) * kron(X[:, j, :], A[:, i, j, :], conj.(Z[:, i, :])), size(res, 1), size(res, 3), size(res, 2)), [1, 3, 2])
        end
    end



    function compress_right!(G::Matrix{T}, rk::Int, epsilon::Float64) where T<:Number
        U, S, V = svd!(G)
        # S ./= S[1]
        
        l   = length(S)
        err = 0.0
        while l > 0 && S[l]^2 + err < epsilon^2
            err += S[l]^2
            l   -= 1 
        end
        rank = rk == -1 ? l : min(l, rk)
        return U[:, 1:rank]    
    end

    function compress_left!(G::Matrix{T}, rk::Int, epsilon::Float64) where T<:Number
        U, S, V = svd!(G)
        # S ./= S[1]
        
        l   = length(S)
        err = 0.0
        while l > 0 && S[l]^2 + err < epsilon^2
            err += S[l]^2
            l   -= 1 
        end
        rank = rk == -1 ? l : min(l, rk)
        return V[:, 1:rank]'
    end

end
