include("tt_cross_fixed.jl")
include("tt_als_utils.jl")

using LinearAlgebra, Random
using .TensorTrainModule
using .ALSToolsModule

function test_somp()
    T = ComplexF64
    n = 10
    m = 100
    A = randn(T, n, m)
    B = A[:, 50] * randn(T, m)' + A[:, 10] * randn(T, m)'
    SA, SB = copy(A), copy(B)
    Z = randn(T, size(A))
    @time idx = somp!(A, B, Z)
    r = length(idx)
    println("OMP ERROR : ", norm(SB - SA[:, idx] * Z[1:r, :]), " RANK ", r)

    A = randn(T, m, n)
    B = A[:, 2] * randn(T, n)' + A[:, 5] * randn(T, n)'
    SA, SB = copy(A), copy(B)
    Z = randn(T, size(A))
    @time idx = somp!(A, B, Z)
    r = length(idx)
    println("idx : ", idx)
    println("STANDING OMP : ", norm(SB - SA[:, idx] * Z[1:r, :]), " RANK ", r)
end



function test_arithm()
    d = 4
    n = 10 * ones(Int, d)
    r = 2  * ones(Int, d + 1)
    r[1], r[end] = 1, 1

    A  = TensorTrain(d, n, r; T=ComplexF64)
    vA = zeros(ComplexF64, prod(A.n))
    vectorize!(A, vA)

    B  = TensorTrain(d, n, r; T=ComplexF64)
    vB = zeros(ComplexF64, prod(B.n))
    vectorize!(B, vB)
    
    C  = A + B
    vC = zeros(ComplexF64, prod(C.n))
    vectorize!(C, vC)
    println("PLUS ERROR : ", norm(vC - (vB + vA)))
end


function test_compress()
    d = 4
    n = 10 * ones(Int, d)
    r = 2  * ones(Int, d + 1)
    r[1], r[end] = 1, 1
    A = TensorTrain(d, n, r; T=ComplexF64) 
    B = TensorTrain(d, n, r; T=ComplexF64)
    C = A + ComplexF64(1e-7 / frobnorm(B)) * B
    compress!(C, 1e-7)
    println("COMPRESS TEST ERROR : ", frobnorm!(C - A) / frobnorm(A))

    C = A + B * ComplexF64(1e-7 / frobnorm(B))
    compress!(C, 1e-7)
    println("COMPRESS TEST ERROR : ", frobnorm!(C - A) / frobnorm(A))
end




function test_maxvol()
    Q   = randn(ComplexF64, 100, 10)
    idx = maxvol(Q)
    C   = Q / Q[idx, :]
    println("MAXVOL DIVIATION FROM 1.0 : ", maximum(abs, C) - 1.0)
end

function test_laplace()
    d = 16
    n = 4
    # M = zeros(Float64, n^d, n^d)

    delta = construct_laplace(d, n)
    # get_matrix!(delta, M)
    # display(M)
    println(delta.r)
end

function test_kronbyvec()
    r1, r2, n, R = 12, 16, 10, 4
    T    = ComplexF64
    A    = randn(T, R, n, n, R)
    X    = randn(T, r1, n, r2)
    Z    = randn(T, r1, n, r2)
    v    = randn(T, R, r2, r2)
    res1 = zeros(T, R, r1, r1)
    res2 = zeros(T, R, r1, r1)    

    @time kronbyvec!(Z, X, A, v, res1)
    kronbyvec_slow!(Z, X, A, v, res2)

    println("KRONBYVEC ERROR : ", norm(res1 - res2)/norm(res1))
end

function test_vecbykron()
    r1, r2, n, R = 12, 16, 10, 4
    T    = ComplexF64
    A    = randn(T, R, n, n, R)
    X    = randn(T, r1, n, r2)
    Z    = randn(T, r1, n, r2)
    v    = randn(T, r1, r1, R)
    res1 = zeros(T, r2, r2, R)
    res2 = zeros(T, r2, r2, R)    

    @time vecbykron!(Z, X, A, v, res1)
    vecbykron_slow!(Z, X, A, v, res2)

    println("VECBYKRON ERROR : ", norm(res1 - res2)/norm(res1))
end

function test_matvec()
    d = 3
    n = 10 * ones(Int, d)
    r = 2  * ones(Int, d + 1)
    r[1], r[end] = 1, 1

    A = TensorTrainMatrix(d, n, r)
    
    x = TensorTrain(d, n, r)
    
    res = zeros(Float64, prod(n))
    y = A * x
    orthogonalize!(y, (1, 1))
    vectorize!(y, res)

    M = zeros(Float64, prod(n), prod(n))
    get_matrix!(A, M)
    
    v = zeros(Float64, prod(n))
    vectorize!(x, v)

    w = M * v

    println("DIFFER IN MATVEC NORM : ", norm(res - w) / norm(w))
end

function test_scalar()
    d = 4
    n = 10 * ones(Int, d)
    r = 2  * ones(Int, d + 1)
    r[1], r[end] = 1, 1

    A = TensorTrain(d, n, r; T=ComplexF64)
    vA = zeros(ComplexF64, prod(A.n))
    vectorize!(A, vA)

    r[2:end-1] .*= 2
    B = TensorTrain(d, n, r; T=ComplexF64)
    vB = zeros(ComplexF64, prod(B.n))
    vectorize!(B, vB)

    val = dot(A, B)
    res = vB' * vA
    println("DOT ERROR : ", abs(val - res))
end

function test_matmat()
    T = ComplexF64
    d = 3
    m = 4 .* ones(Int, d)
    r = 3 .* ones(Int, d+1)
    r[1], r[end] = 1, 1

    Mat_A = zeros(T, prod(m), prod(m))
    A = TensorTrainMatrix(d, m, r; T=T)
    get_matrix!(A, Mat_A)

    Mat_B = zeros(T, prod(m), prod(m))
    B = TensorTrainMatrix(d, m, r; T=T)
    get_matrix!(B, Mat_B)    

    Mat_C = zeros(T, prod(m), prod(m))
    C = A * B
    get_matrix!(C, Mat_C)
    println("MatMat DIFFER : ", norm(Mat_C - Mat_A * Mat_B))
end

function test_unitary()
    d, n = 4, 10
    T = ComplexF64
    Mat_Q = zeros(T, n^d, n^d)
    Q = get_unitary_rk1(d, n .* ones(Int, d); T=T)
    get_matrix!(Q, Mat_Q)
    println("ORTHOGONALITY ERROR : ", norm(Mat_Q * Mat_Q' - I)) 
end

function test_diagonal()
    d, n = 7, 10
    T = Float64
    f = FuncTensor(n .* ones(Int, d), x::Vector{Int} -> 1.0 / sum(x)^2, T)
    @time D = get_diagonal(f)
    # Mat_D = zeros(T, prod(D.m), prod(D.m))
    # get_matrix!(D, Mat_D)
    # display(Mat_D)
end



function tt_cross_test()
    a = MersenneTwister(67)
    
    for T in [Float64, ComplexF64]
        
        funcs = [
                i::Vector{Int} -> sqrt(sum(i)),
                i::Vector{Int} -> sin(sum(i)),
                i::Vector{Int} -> 1.0 / sqrt(sum(i)),
                i::Vector{Int} -> exp(sum(i)) 
            ]


        for tol in [1e-3, 1e-5, 1e-7]
            for d in 5:7
                for nk in 10:15
                    n = nk .* ones(Int, d)
                    vecf = zeros(T, prod(n)) 
                    vecx = zeros(T, prod(n))
                    for i in 1:length(funcs)
                        f    = FuncTensor(n, funcs[i], T)
                        construct!(f, vecf)    
                        
                        x, sweep = TensorTrain(f, tol, "cross")

                        vectorize!(x, vecx)
                        err = norm(vecx - vecf) / norm(vecx)
                        if err > tol || sweep > 3 
                            println("INFO: d=$d, n=$(nk), f=$i, T=$T, acc=$tol")
                            println("TT-CROSS ERROR  : $(norm(vecx - vecf) / norm(vecx))")
                            println("TT-CROSS RANKS  : $(x.r)")
                            println("TT-CROSS SWEEPS : $sweep")
                        end
                    end
                end
            end
        end
    end
end

function test_tt_svd()
    a = MersenneTwister(67)
    for T in [Float64, ComplexF64]
        
        funcs = [
                i::Vector{Int} -> 1.0 / sum(i),
                # i::Vector{Int} -> sqrt(sum(i)),
                # i::Vector{Int} -> sin(sum(i)),
                # i::Vector{Int} -> 1.0 / sqrt(sum(i)),
                # i::Vector{Int} -> exp(sum(i)) 
            ]


        for tol in [1e-3, 1e-5, 1e-7]
            for d in 3:5
                for nk in 5:7
                    n = nk .* ones(Int, d)
                    vecf = zeros(T, prod(n)) 
                    vecx = zeros(T, prod(n))
                    for i in 1:length(funcs)
                        f    = FuncTensor(n, funcs[i], T)
                        construct!(f, vecf)    
                        
                        x = TensorTrain(vecf, n, tol)

                        vectorize!(x, vecx)
                        err = norm(vecx - vecf) / norm(vecx)
                        if err > tol 
                            println("INFO: d=$d, n=$(nk), f=$i, T=$T, acc=$tol")
                            println("TT-SVD ERROR  : $(norm(vecx - vecf) / norm(vecx))")
                            println("TT-SVD RANKS  : $(x.r)")
                        end
                    end
                end
            end
        end
    end
end

function test_orthogonalize()
    d = 4
    n = 10 * ones(Int, d)
    r = 2 * ones(Int, d + 1)
    r[1], r[end] = 1, 1 


    T  = TensorTrain(d, n, r; T=ComplexF64)
    println(T(11))
    vT = zeros(ComplexF64, prod(T.n))
    cT = zeros(ComplexF64, prod(T.n))
    vectorize!(T, vT)
    for i in 2:d
        for j in i:d
            orthogonalize!(T, (i, j))
            vectorize!(T, cT)
            println("ORTHO TO ", (i, j), " ERROR ", norm(cT - vT))

            println("INTERFACE MATRIX ORTHOGONALITY ERROR : ", check_ortho(T))
        end
    end
end


function main()
    """
    test_orthogonalize()
    test_tt_svd()
    """
    tt_cross_test()
    """
    test_diagonal()
    test_unitary()
    test_matmat()
    test_matmat()
    test_somp()
    
    test_arithm()
    test_maxvol()
    test_compress()
    test_laplace()
    test_kronbyvec()
    test_vecbykron()
    test_scalar()
    test_matvec()
    """
end
main()
