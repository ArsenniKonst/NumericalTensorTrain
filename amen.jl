isdefined(@__MODULE__, :TensorTrainModule) || include("tt_cross.jl") # FIX: Reuse TT types when AMEn is loaded after the Hamiltonian module.
isdefined(@__MODULE__, :ALSToolsModule) || include("tt_als_utils.jl") # FIX: Avoid redefining existing contraction utilities.

module AMEnModule
    using LinearAlgebra, Tullio, LinearOperators, IterativeSolvers, Plots
    using ..TensorTrainModule
    using ..ALSToolsModule
    
    export AMEn!

    mutable struct LocalRightSide{T <: Number}
        d   ::Int
        curn::Vector{Int}
        L   ::Vector{Matrix{T}}
        R   ::Vector{Matrix{T}}   
        b   ::TensorTrain{T}
        dir ::Bool
        k   ::Int
        E   ::Int


        function LocalRightSide(b::TensorTrain{T}, x::TensorTrain{T}; init_dir = true) where T <: Number
            @assert b.d == x.d
            d = x.d
            curn = [x.r[s] * b.n[s] * x.r[s+1] for s in 1:d]
            L::Vector{Matrix{T}} = [zeros(T, x.r[s], b.r[s])     for s in 1:d]
            R::Vector{Matrix{T}} = [zeros(T, b.r[s+1], x.r[s+1]) for s in 1:d]
            L[1]   = reshape([1.0], 1, 1)
            R[end] = reshape([1.0], 1, 1)

            if init_dir
                for s in d-1:-1:1
                    kronbyvec!(x[s+1], b[s+1], R[s+1], R[s])
                end 
            else 
                for s in 2:d
                    vecbykron!(x[s-1], b[s-1], L[s-1], L[s])
                end 
            end
            new{T}(d, curn, L, R, b, init_dir, init_dir ? 1 : d, b.E)
        end
    end

    function construct!(f::LocalRightSide{T}, z::Vector{T}) where T<:Number
        """
        za, na, ra = size(f.L[f.k], 1), size(f.b[f.k], 2), size(f.R[f.k], 2)
        R1, R2     = size(f.b[f.k], 1), size(f.b[f.k], 3)
        tmp  = zeros(Float64, za, na * R2) 
        tmp .= @views f.L[f.k] * reshape(f.b[f.k], R1, :)
        z   .= @views reshape(reshape(tmp, :, R2) * f.R[f.k], :)
        """
        for i in 1:f.b.r[f.k], j in 1:f.b.r[f.k+1]
            z .+= @views kron(f.R[f.k][j, :], f.b[f.k][i, :, j], f.L[f.k][:, i])
        end
        z   .*= 2.0^f.E
    end


    function partial_construct!(f::LocalRightSide{T}, b::Matrix{T}, z::Vector{T}, dir::Bool) where T<:Number
        if dir
            for j in 1:f.b.r[f.k+1]
                z .+= @views kron(f.R[f.k][j, :], b[:, j])
            end
        else
            for i in 1:f.b.r[f.k]
                z .+= @views kron(b[i, :], f.L[f.k][:, i])
            end
        end 
    end

    function update!(f::LocalRightSide{T}, V::Array{T, 3}) where T<:Number
        if f.dir
            f.k += 1
            if size(f.R[f.k-1]) != (f.b.r[f.k], size(V, 3))
                f.R[f.k-1]       = zeros(T, f.b.r[f.k], size(V, 3))
                f.L[f.k]         = zeros(T, size(V, 3), f.b.r[f.k])

                f.curn[f.k-1] = size(f.L[f.k-1], 1) * f.b.n[f.k-1] * size(f.R[f.k-1], 2)
                f.curn[f.k]   = size(f.L[f.k], 1) * f.b.n[f.k] * size(f.R[f.k], 2)
            end
            vecbykron!(V, f.b[f.k-1], f.L[f.k-1], f.L[f.k])
            f.dir = f.k < f.d
        else
            f.k -= 1
            if size(f.L[f.k+1]) != (size(V, 1), f.b.r[f.k+1])
                f.L[f.k+1]     = zeros(T, size(V, 1), f.b.r[f.k+1])
                f.R[f.k]       = zeros(T, f.b.r[f.k+1], size(V, 1))

                f.curn[f.k+1] =  size(f.L[f.k+1], 1) * f.b.n[f.k+1] * size(f.R[f.k+1], 2)
                f.curn[f.k]   =  size(f.L[f.k], 1) * f.b.n[f.k] * size(f.R[f.k], 2)
            end
            kronbyvec!(V, f.b[f.k+1], f.R[f.k+1], f.R[f.k])
            f.dir = (f.k <= 1)
        end
    end 

    function grad_info(f::LocalRightSide{T}) where T<:Number
        if f.dir
            @tullio M[a, i, m] := f.L[f.k][a, l] * f.b[f.k][l, i, m] 
            return reshape(2.0^f.E .* M, :, f.b.r[f.k+1])
        else
            @tullio M[l, i, c] := f.b[f.k][l, i, m] * f.R[f.k][m, c] 
            return reshape(2.0^f.E .* M, f.b.r[f.k], :)
        end
    end








    mutable struct LocalMatrix{T <: Number}
        d      ::Int
        cursize::Vector{Tuple{Int, Int}}
        L      ::Vector{Array{T, 3}}
        R      ::Vector{Array{T, 3}}   
        A      ::TensorTrainMatrix{T}
        dir    ::Bool
        k      ::Int
        E      ::Int

        function LocalMatrix(A::TensorTrainMatrix{T}, x::TensorTrain{T}, z::TensorTrain{T}; init_dir=true) where T<:Number
            @assert A.d == x.d
            @assert z.d == x.d
            d = x.d
            cursize = [(z.r[s] * A.m[s] * z.r[s+1], x.r[s] * A.m[s] * x.r[s+1]) for s in 1:d]
            L::Vector{Array{T, 3}} = [zeros(T, z.r[s], x.r[s], A.r[s])       for s in 1:d]
            R::Vector{Array{T, 3}} = [zeros(T, A.r[s+1], z.r[s+1], x.r[s+1]) for s in 1:d]
            L[1]   = reshape([1.0], 1, 1, 1)
            R[end] = reshape([1.0], 1, 1, 1)

            if init_dir
                for s in d-1:-1:1
                    kronbyvec!(z[s+1], x[s+1], A[s+1], R[s+1], R[s])
                end 
            else 
                for s in 2:d
                    vecbykron!(z[s-1], x[s-1], A[s-1], L[s-1], L[s])
                end 
            end
            new{T}(d, cursize, L, R, A, init_dir, init_dir ? 1 : d, A.E)
        end
    end

    function construct!(B::LocalMatrix{T}, G::Matrix{T}) where T<:Number
        # n^2r^4R^2
        R1 = size(B.L[B.k], 3)
        R2 = size(B.R[B.k], 1)
        for l in 1:R1, m in 1:R2
            G .+= @views kron(B.R[B.k][m, :, :], B.A[B.k][l, :, :, m], B.L[B.k][:, :, l])
        end
        G .*= 2.0^B.E
    end

    function partial_construct!(B::LocalMatrix{T}, A::Array{T, 3}, G::Matrix{T}; dir::Bool) where T<:Number
        if dir
            for m in 1:size(A, 3)
                G .+= @views kron(B.R[B.k][m, :, :], A[:, :, m])
            end
        else
            for l in 1:size(A, 1)
                G .+= @views kron(A[l, :, :], B.L[B.k][:, :, l])
            end
        end
    end

    function update!(B::LocalMatrix{T}, V::Array{T, 3}, W::Array{T, 3}) where T<:Number
        if B.dir
            B.k += 1

            if size(B.R[B.k-1]) != (B.A.r[B.k], size(V, 3), size(W, 3))
                B.R[B.k-1]       = zeros(T, B.A.r[B.k], size(V, 3), size(W, 3))
                B.L[B.k]         = zeros(T, size(V, 3), size(W, 3), B.A.r[B.k])


                nwsize = ( size(B.L[B.k-1], 1) * B.A.m[B.k-1] * size(B.R[B.k-1], 2),
                size(B.L[B.k-1], 2) * B.A.m[B.k-1] * size(B.R[B.k-1], 3) )
                B.cursize[B.k-1] = nwsize

                nwsize = ( size(B.L[B.k], 1) * B.A.m[B.k] * size(B.R[B.k], 2),
                size(B.L[B.k], 2) * B.A.m[B.k] * size(B.R[B.k], 3) )
                B.cursize[B.k]   = nwsize
            end
            vecbykron!(V, W, B.A[B.k-1], B.L[B.k-1], B.L[B.k])
            B.dir = B.k < B.d
        else
            B.k -= 1

            if size(B.L[B.k+1]) != (size(V, 1), size(W, 1), B.A.r[B.k+1])
                B.L[B.k+1]          = zeros(T, size(V, 1), size(W, 1), B.A.r[B.k+1])
                B.R[B.k]            = zeros(T, B.A.r[B.k+1], size(V, 1), size(W, 1))

                nwsize = ( size(B.L[B.k+1], 1) * B.A.m[B.k+1] * size(B.R[B.k+1], 2),
                size(B.L[B.k+1], 2) * B.A.m[B.k+1] * size(B.R[B.k+1], 3) )
                B.cursize[B.k+1] = nwsize 

                nwsize = ( size(B.L[B.k], 1) * B.A.m[B.k] * size(B.R[B.k], 2),
                size(B.L[B.k], 2) * B.A.m[B.k] * size(B.R[B.k], 3) ) 
                B.cursize[B.k] = nwsize
            end
            kronbyvec!(V, W, B.A[B.k+1], B.R[B.k+1], B.R[B.k])
            B.dir = (B.k <= 1)
        end
    end

    function grad_info(B::LocalMatrix{T}) where T<:Number
        if B.dir
            za, zb = size(B.L[B.k], 1), size(B.L[B.k], 2)
            na, nb = size(B.A[B.k], 2), size(B.A[B.k], 3)
            @tullio M[a, i, b, j, m] := B.L[B.k][a, b, l] * B.A[B.k][l, i, j, m] 
            return reshape(2.0^B.E .* M, za * na, zb * nb, :)
        else
            ra, rb = size(B.R[B.k], 2), size(B.R[B.k], 3)
            na, nb = size(B.A[B.k], 2), size(B.A[B.k], 3)
            @tullio M[l, i, c, j, d] := B.A[B.k][l, i, j, m] * B.R[B.k][m, c, d] 
            return reshape(2.0^B.E .* M, :, na * ra, nb * rb)
        end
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

    struct AdjMatvecTmp{T <: Number}
        tmp1::Matrix{T}
        tmp2::Matrix{T}
        tmp3::Matrix{T}
        w   ::Vector{T}
       
        function AdjMatvecTmp(za, zb, Ra, Rb, ra, rb; T::Type{<:Number})
            w = zeros(T, zb * rb * rb)
            tmp1 = zeros(T, Ra * za, rb)
            tmp2 = zeros(T, za * rb, Rb)
            tmp3 = zeros(T, rb * Rb, zb)
            new{T}(tmp1, tmp2, tmp3, w)
        end
    end


    function matvec!(B::LocalMatrix{T}, M::MatvecTmp{T},
                            res::AbstractVector{T}, v::AbstractVector{T}, a::T, b::T) where T<:Number
        za, zb = size(B.L[B.k], 1), size(B.L[B.k], 2)
        ra, rb = size(B.R[B.k], 2), size(B.R[B.k], 3)
        Ra, Rb = size(B.A[B.k], 2), size(B.A[B.k], 3)
        # @assert length(v)   == zb * Rb * rb
        # @assert length(res) == za * Ra * ra

        fill!(M.w, zero(T))
        R1 = size(B.L[B.k], 3)
        R2 = size(B.R[B.k], 1)
        for i in 1:R1 
            mul!(M.tmp1, B.L[B.k][:, :, i], reshape(v, zb, :)) # r^4
            for j in 1:R2
                mul!(M.tmp2, B.A[B.k][i, :, :, j], reshape(transpose(M.tmp1), Rb, :)) # r^4
                mul!(M.tmp3, B.R[B.k][j, :, :],    reshape(transpose(M.tmp2), rb, :)) # r^4
                M.w   .+= @views reshape(transpose(M.tmp3), :)
            end
        end
        M.w   .*= 2.0^B.E 
        res .= a .* M.w .+ b .* res 
    end

    function adj_matvec!(B::LocalMatrix{T}, M::AdjMatvecTmp{T},
                    res::AbstractVector{T}, v::AbstractVector{T}, a::T, b::T) where T<:Number
        za, zb = size(B.L[B.k], 1), size(B.L[B.k], 2)
        ra, rb = size(B.R[B.k], 2), size(B.R[B.k], 3)
        Ra, Rb = size(B.A[B.k], 2), size(B.A[B.k], 3)
        # @assert length(v)   == za * Ra * ra
        # @assert length(res) == zb * Rb * rb

        fill!(M.w, zero(T))
        R1 = size(B.L[B.k], 3)
        R2 = size(B.R[B.k], 1)
        for j in 1:R2
            mul!(M.tmp1, reshape(v, :, ra), B.R[B.k][j, :, :])     # r^4
            for i in 1:R1
                mul!(M.tmp2, reshape(transpose(M.tmp1), :, Ra), B.A[B.k][i,  :, :, j])
                mul!(M.tmp3, reshape(transpose(M.tmp2), :, za), B.L[B.k][i, :, :]    )
                M.w   .+= @views reshape(transpose(M.tmp3), :)
            end
        end
        M.w   .*= 2.0^B.E
        res .= a .* M.w .+ b .* res
    end


    """
    mutable struct ALSgrad{T <: Number}
        M::LocalMatrix{T}
        h::LocalRightSide{T}
        z::TensorTrain{T}
        dir::Bool


        function ALSgrad_iter(M::LocalMatrix{T}, h::LocalRightSide{T}, 
                            z::TensorTrain{T}, x::TensorTrain{T}, k::Int, dir::Bool) where T<:Number
            w          = zeros(T, M.cursize[1])
            construct!(h, w)
            G          = zeros(T, M.cursize)
            construct!(M, G)
            w .-= @views 2.0^x.E .* (G * reshape(x.U[k], :))

            z.U[k]    .= reshape(w, z.r[k], z.n[k], z.r[k+1])
            z.orthmode = dir ? (k+1, k+1) : (k-1, k-1)
            update!(M, z.U[k], x.U[k])
            update!(h, z.U[k])
        end

        function ALSgrad(A::TensorTrainMatrix{T}, x::TensorTrain{T}, b::TensorTrain{T}, rk::Int; dir=true) where T<:Number
            @assert A.d == x.d
            @assert x.d == b.d
            d = x.d
            r = rk .* onse(Int, d+1)
            r[1], r[end] = 1, 1 

            z = TensorTrain{T}(d, x.n, r; T=T) 
            M = LocalMatrix{T}(A, z, x)
            h = LocalRightSide{T}(b, z)
            z.E    = 0
            range1 = dir ? (1:d-1) : (d:-1:2)
            range2 = dir ? (d:-1:2)d : (1:d-1)

            for k in range1 
                ALSgrad_iter(M, h, z, x, k, dir)
            end

            for k in range2  
                ALSgrad_iter(M, h, z, x, k, !dir)
            end
            
            ind = dir ? 1 : d
            w = zeros(T, M.cursize[1])
            construct!(h, w)
            G = zeros(T, M.cursize)
            construct!(M, G)
            w .-= @views 2.0^x.E .* (G * reshape(x.U[ind], :))
            z[ind] = reshape(w, z.r[ind], z.n[ind], z.r[ind+1])

            new{T}(M, h, z, dir) 
        end
    end

    function get_vagon(S::ALSgrad{T}, A::Array{T, 3}, b::Matrix{T}, V::Matrix{T}) where T<:Number
        tmp = 
        w   = zeros(T, )
        partial_construct!(h, b, w, S.dir)
        G   = zeros(T, )
        partial_construct!(M, A, G, S.dir)
        w .-= @views G * reshape(V, :)
        gradsize = S.dir ? (size(A, 1), z.r[S.M.k]) : (z.r[S.M.k], size(A, 3))
        update!(S.M, z.U[S.M.k], tmp)
        update!(S.h, z.U[S.M.k], tmp)
        reshape(w, size(A, 1), gradsize)
    end
    """

    mutable struct LocalSystem{T <: Number}
        d        ::Int
        B        ::LocalMatrix{T}
        f        ::LocalRightSide{T}
        cursize  ::Vector{Tuple{Int, Int}}
        dir      ::Bool
        k        ::Int
        is_posdef::Bool

        function LocalSystem(A::TensorTrainMatrix{T}, x::TensorTrain{T}, b::TensorTrain{T}; 
                                                      is_posdef=true, init_dir=true) where T<:Number

            B = LocalMatrix(A, x, x; init_dir=init_dir)
            f = LocalRightSide(b, x; init_dir=init_dir)
            new{T}(A.d, B, f, B.cursize, init_dir, init_dir ? 1 : d, is_posdef)
        end
    end



    function solve!(S::LocalSystem{T}, V::Array{T, 3}; crit_size=2000, maxiter=500) where T<:Number
        n    = S.cursize[S.k][2]
        x    = zeros(T, n)
        z    = zeros(T, n)
        construct!(S.f, z)
        solveslow = n < crit_size

        if n >= crit_size
            za, zb = size(S.B.L[S.B.k], 1), size(S.B.L[S.B.k], 2)
            ra, rb = size(S.B.R[S.B.k], 2), size(S.B.R[S.B.k], 3)
            Ra, Rb = size(S.B.A[S.B.k], 2), size(S.B.A[S.B.k], 3)
            M = MatvecTmp(za, zb, Ra, Rb, ra, rb; T=T)

            if S.is_posdef

                D = (B::LocalMatrix{T}, N::MatvecTmp{T}) -> LinearOperator(
                    T, n, n, 
                    true, true,             
                    (res, v, a, b) ->  matvec!(B, N, res, v, a, b),   
                )
                
                x, ch  = cg(D(S.B, M), z; reltol=1e-12, log=true, maxiter=maxiter)
                solveslow = !ch.isconverged
            else
                D = (B::LocalMatrix{T}, NR::MatvecTmp{T}, NL::AdjMatvecTmp{T}) -> LinearOperator(
                    T, n, n, 
                    false, false,             
                    (res, v, a, b) ->     matvec!(B, NR, res, v, a, b),   
                    (res, v, a, b) -> adj_matvec!(B, NL, res, v, a, b), 
                ) 

                N = AdjMatvecTmp(za, zb, Ra, Rb, ra, rb; T=T)
                x, ch  = gmres(D(S.B, M, N), z; restart=maxiter, reltol=1e-12, log=true, maxiter=maxiter)
                solveslow = !ch.isconverged
            end
        
            if solveslow
                println("did not converge")
            end    
        end

        if solveslow
            G   = zeros(T, n, n)
            construct!(S.B, G)    
            x  .= G \ z
        end
        V .= @views reshape(x, size(V))
    end


    function update!(S::LocalSystem{T}, V::Array{T, 3}) where T<:Number
        update!(S.B, V, V)
        update!(S.f, V)
        S.cursize .= S.B.cursize
        if S.dir
            S.k  += 1
            S.dir = S.k < S.d 
        else
            S.k  -= 1
            S.dir = S.k <= 1 
        end
    end


    # SHOULD I?
    # G .*= norm(b) / norm(G)
    function svd_apprx(A::Array{T, 3}, b::Matrix{T}, V::Matrix{T}, dir::Bool, rk::Int, epsilon::Float64) where T<:Number
        
         if dir
            M = zeros(T, size(A, 1), size(A, 3), size(V, 2))
            for r in size(M, 2)
                @views M[:, r, :] .= -A[:, :, r] * V
            end
            G   = [reshape(M, size(A, 1), :) b]
            
            return compress_right!(G, rk, epsilon)    
        else
            M = zeros(T, size(A, 1), size(V, 1), size(A, 2))
            for l in size(V, 1), r in size(A, 1)
                @views M[r, l, :] .= -A[r, :, :] * V[l, :]
            end
            G   = [reshape(M, :, size(M, 3)) ; b]

            return compress_left!(G, rk, epsilon) 
        end
    end

    # function als_apprx()
    # end

    function grad_info(S::LocalSystem{T}, V::Matrix{T}, rk::Int, epsilon::Float64) where T<:Number
        A = grad_info(S.B)
        b = grad_info(S.f)
        svd_apprx(A, b, V, S.dir, rk, epsilon)
    end


    function AMEn_sweep!(A::TensorTrainMatrix{T}, x::TensorTrain{T}, b::TensorTrain{T}; 
                              epsilon=1e-6, mode="svd", is_posdef=true, rk=3, crit_size=2000)  where T<:Number

        x.d == A.d      || throw(ArgumentError("x and A dimension mismatch"))
        x.d == b.d      || throw(ArgumentError("x and A dimension mismatch"))

        d = x.d
        orthogonalize!(x, (1, 1))
        S = LocalSystem(A, x, b; is_posdef=is_posdef) 
        stpeps = epsilon / sqrt(d-1)
        x.E = 0

        for k in 1:d-1
            V          = zeros(T, x.r[k], x.n[k], x.r[k+1])
            solve!(S, V; crit_size=crit_size)

            M          = grad_info(S, reshape(V, :, x.r[k+1]), rk, stpeps)
            vagon      = @views [reshape(V, :, x.r[k+1]) M]
            res        = compress_right!(vagon, -1, stpeps)

            x.U[k]     = reshape(res, x.r[k], x.n[k], :)
            x.r[k+1]   = size(x[k], 3)
            x.orthmode = (k+1, k+1)
            update!(S, x.U[k])
        end

        for k in d:-1:2   
            V          = zeros(T, x.r[k], x.n[k], x.r[k+1])
            solve!(S, V; crit_size=crit_size)
            
            M          = grad_info(S, reshape(V, x.r[k], :), rk, stpeps)
            vagon      = @views [reshape(V, x.r[k], :) ; M]
            res        = compress_left!(vagon, -1, stpeps)

            x.U[k]     = reshape(res, :, x.n[k], x.r[k + 1])
            x.r[k]     = size(x[k], 1) 
            x.orthmode = (k-1, k-1)
            update!(S, x.U[k])
        end

        V    = zeros(T, x.r[1], x.n[1], x.r[2])
        solve!(S, V; crit_size=crit_size)
        x[1] = V
    end


    function TT_ALS!(A::TensorTrainMatrix{T}, x::TensorTrain{T}, b::TensorTrain{T}; 
                              epsilon=1e-6, is_posdef=true, crit_size=2000)  where T<:Number
        @assert x.d == A.d
        @assert x.d == b.d
        d = x.d
        orthogonalize!(x, (1, 1))
        S = LocalSystem(A, x, b; is_posdef=is_posdef) 
        stpeps = epsilon / sqrt(d-1)
        x.E = 0

        for k in 1:d-1
            V          = zeros(T, x.r[k], x.n[k], x.r[k+1])
            solve!(S, V; crit_size=crit_size)
            res        = compress_right!(reshape(V, :, x.r[k+1]), -1, stpeps)

            x.U[k]     = reshape(res, x.r[k], x.n[k], :)
            x.r[k+1]   = size(x[k], 3)
            x.orthmode = (k+1, k+1)
            update!(S, x.U[k])
        end

        for k in d:-1:2   
            V          = zeros(T, x.r[k], x.n[k], x.r[k+1])
            solve!(S, V; crit_size=crit_size)
            res        = compress_left!(reshape(V, x.r[k], :), -1, stpeps)

            x.U[k]     = reshape(res, :, x.n[k], x.r[k + 1])
            x.r[k]     = size(x[k], 1) 
            x.orthmode = (k-1, k-1)
            update!(S, x.U[k])
        end

        V    = zeros(T, x.r[1], x.n[1], x.r[2])
        solve!(S, V; crit_size=crit_size)
        x[1] = V
    end


    function AMEn!(A::TensorTrainMatrix{T}, b::TensorTrain{T}; maxiter=8, epsilon=1e-7, kappa=1.0,
                                mode="svd", is_posdef=true, rk=5, crit_size=3000, verbose=false)  where T<:Number

        @assert A.d == b.d
        @assert A.m == b.n
        d   = b.d
        n   = copy(b.n)

        orthogonalize!(b, (1, 1))
        nrmb     = frobnorm(b)

        x        = TensorTrain(d, n, ones(Int, d+1); T=T)
        nrm      = frobnorm!(b - A * x) / nrmb
        iter     = 1
        cnvrgarr = []

        while iter <= maxiter && nrm > epsilon/kappa
            AMEn_sweep!(A, x, b; epsilon=epsilon, mode=mode, is_posdef=is_posdef, rk=rk, crit_size=crit_size)
            compress!(x, epsilon/10; restore_ortho=true)
            nrmnew = frobnorm!(b - A * x) / nrmb
            
            if verbose
                println(nrmnew) 
                push!(cnvrgarr, nrmnew)
                println(x.r)
            end

            if abs(nrm - nrmnew) < epsilon/10
                break
            end 
            nrm = nrmnew

            iter += 1
        end
        (x, cnvrgarr)  
    end
end 
