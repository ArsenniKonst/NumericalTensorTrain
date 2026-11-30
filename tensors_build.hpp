#ifndef TENSORS_BUILD_HPP
#define TENSORS_BUILD_HPP

#include "spec_func.hpp"
#include "COP.hpp"
#include "tensor.hpp"


void heis_number_to_indices(const int k, int & l, int & m, int & s){
    int diff = 0; int i=0;
    l = 0; m = 0; s = 0;
    while(diff >= 0){
        diff = k - (i+1)*(i+1);
        i++;
    }
    l = i-1;
    int k_ = k - l*l;
    if(k_ == 0){
        return;
    }else{
        m = (k_+1)/2;
        s = (k_+1)%2;
    }
}

double K_lm(const int l, const int m){
    return sqrt((2.*l+1.)*double(factorial(l-std::abs(m)))/(4*M_PI*double(factorial(l+std::abs(m)))));
}

template<typename T>
class heis_2D{
    SpecFunc sf;
    COP cop;
    int l_max=0;
    int N_theta;
    double d_theta;
    double mu_heis(const int l, const int m, const int s, const double beta){
        double val = sqrt(pow(2*M_PI,1.5)/sqrt(beta)*sf.Infeld_func(beta, l+0.5,eps))*K_lm(l,m);
        if(m == 0){
            return val;
        }else{
            return sqrt(2)*val;
        }
    }
public:
    bool parallel = false;
    double eps = 1.e-6;
    void init(const int l_max_, const int N_theta_ = 300){
        l_max = l_max_;
        cop.init_Legendre_Pol(l_max);
        cop.calc_Legendre_Pol_derivatives();
        N_theta = N_theta_;
        d_theta = M_PI/N_theta;
    }

    //        3
    //        |
    //  t = 2—o—0
    //        |
    //        1
    Tensor<T> heis_2D_tensor4(const double J0, const double J1, const double J2, const double J3, const double h, const double Temp){
        int n = (l_max+1)*(l_max+1);
        std::vector<int64_t> size{n,n,n,n};
        Tensor<T> result(size);

        typename Tensor<T>::Iterator1 it(&result);
        for(int n3 = 0; n3 < n; n3++){
            for(int n2 = 0; n2 < n; n2++){
                for(int n1 = 0; n1 < n; n1++){
                    for(int n0 = 0; n0 < n; n0++){
                        T r = 0;
                        int l0,m0,s0,l1,m1,s1,l2,m2,s2,l3,m3,s3;
                        heis_number_to_indices(n0,l0,m0,s0);
                        heis_number_to_indices(n1,l1,m1,s1);
                        heis_number_to_indices(n2,l2,m2,s2);
                        heis_number_to_indices(n3,l3,m3,s3);

                        T coeff = mu_heis(l0, m0, s0, J0/Temp)*mu_heis(l1, m1, s1, J1/Temp)*mu_heis(l2, m2, s2, J2/Temp)*mu_heis(l3, m3, s3, J3/Temp);

                        double d1, d2, d3, d4, d5, d6, d7, d8;
                        d1 = (((m0-m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2+s3));
                        d2 = (((m0-m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2-s3));
                        d3 = (((m0-m1) == (m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2-s3));
                        d4 = (((m0-m1) == -(m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2+s3));
                        d5 = (((m0+m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2+s3));
                        d6 = (((m0+m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2-s3));
                        d7 = (((m0+m1) == (m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2-s3));
                        d8 = (((m0+m1) == -(m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2+s3));

                        coeff *= (d1+d2+d3+d4+d5+d6+d7+d8)*M_PI/4;

                        #pragma omp parallel for reduction(+:r) if(parallel)
                        for(int i = 0; i < N_theta; i++){
                            double theta = i*d_theta;
                            double x = cos(theta);
                            r += d_theta*sin(theta)*exp(h/Temp*x)*cop.P(l0,m0,x)*cop.P(l1,m1,x)*cop.P(l2,m2,x)*cop.P(l3,m3,x);
                        }

                        r *= coeff;
                        result[std::vector<int64_t>{n0,n1,n2,n3}] = r;
                    }
                }
            }
        }
        return result;
    }

    //        3
    //        |
    //      2—o—0  
    //        |
    //        1
    std::vector<Tensor<T>> heis_2D_tensor3(const double J0, const double J1, const double J3, const double h, const double Temp){
        int n = (l_max+1)*(l_max+1);
        std::vector<int64_t> size{n,n,1,n};
        Tensor<T> result(size);

        typename Tensor<T>::Iterator1 it(&result);
        for(int n3 = 0; n3 < n; n3++){
            for(int n1 = 0; n1 < n; n1++){
                for(int n0 = 0; n0 < n; n0++){
                    T r = 0;
                    int l0,m0,s0,l1,m1,s1,l3,m3,s3;
                    heis_number_to_indices(n0,l0,m0,s0);
                    heis_number_to_indices(n1,l1,m1,s1);
                    heis_number_to_indices(n3,l3,m3,s3);
                    int m2 = 0; int s2 = 0;

                    T coeff = mu_heis(l0, m0, s0, J0/Temp)*mu_heis(l1, m1, s1, J1/Temp)*mu_heis(l3, m3, s3, J3/Temp);

                    double d1, d2, d3, d4, d5, d6, d7, d8;
                    d1 = (((m0-m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2+s3));
                    d2 = (((m0-m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2-s3));
                    d3 = (((m0-m1) == (m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2-s3));
                    d4 = (((m0-m1) == -(m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2+s3));
                    d5 = (((m0+m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2+s3));
                    d6 = (((m0+m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2-s3));
                    d7 = (((m0+m1) == (m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2-s3));
                    d8 = (((m0+m1) == -(m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2+s3));

                    coeff *= (d1+d2+d3+d4+d5+d6+d7+d8)*M_PI/4;

                    #pragma omp parallel for reduction(+:r) if(parallel)
                    for(int i = 0; i < N_theta; i++){
                        double theta = i*d_theta;
                        double x = cos(theta);
                        r += d_theta*sin(theta)*exp(h/Temp*x)*cop.P(l0,m0,x)*cop.P(l1,m1,x)*cop.P(l3,m3,x);
                    }

                    r *= coeff;
                    result[std::vector<int64_t>{n0,n1,0,n3}] = r;
                }
            }
        }
        Tensor<T> result1 = result;
        result1.rebuild_with_permutation(std::vector<int>{2,1,0,3});
        std::vector<Tensor<T>> res;
        res.push_back(result); 
        res.push_back(result1);
        return res;
    }

    std::vector<Tensor<T>> heis_2D_tensor2(const double J0, const double J1, const double h, const double Temp){
        int n = (l_max+1)*(l_max+1);
        std::vector<int64_t> size{n,n,1,1};
        Tensor<T> result(size);

        typename Tensor<T>::Iterator1 it(&result);
        for(int n1 = 0; n1 < n; n1++){
            for(int n0 = 0; n0 < n; n0++){
                T r = 0;
                int l0,m0,s0,l1,m1,s1;
                heis_number_to_indices(n0,l0,m0,s0);
                heis_number_to_indices(n1,l1,m1,s1);
                int m2 = 0; int s2 = 0;
                int m3 = 0; int s3 = 0;

                T coeff = mu_heis(l0, m0, s0, J0/Temp)*mu_heis(l1, m1, s1, J1/Temp);

                double d1, d2, d3, d4, d5, d6, d7, d8;
                d1 = (((m0-m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2+s3));
                d2 = (((m0-m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2-s3));
                d3 = (((m0-m1) == (m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2-s3));
                d4 = (((m0-m1) == -(m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2+s3));
                d5 = (((m0+m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2+s3));
                d6 = (((m0+m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2-s3));
                d7 = (((m0+m1) == (m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2-s3));
                d8 = (((m0+m1) == -(m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2+s3));

                coeff *= (d1+d2+d3+d4+d5+d6+d7+d8)*M_PI/4;

                #pragma omp parallel for reduction(+:r) if(parallel)
                for(int i = 0; i < N_theta; i++){
                    double theta = i*d_theta;
                    double x = cos(theta);
                    r += d_theta*sin(theta)*exp(h/Temp*x)*cop.P(l0,m0,x)*cop.P(l1,m1,x);
                }

                r *= coeff;
                result[std::vector<int64_t>{n0,n1,0,0}] = r;
            }
        }
        
        Tensor<T> result1 = result;
        result1.rebuild_with_permutation(std::vector<int>{2,1,0,3});
        std::vector<Tensor<T>> res;
        res.push_back(result); 
        res.push_back(result1);
        return res;
    }

    Tensor<T> heis_2D_tensorM(const double J0, const double J1, const double J2, const double J3, const double h, const double Temp){
        int n = (l_max+1)*(l_max+1);
        std::vector<int64_t> size{n,n,n,n};
        Tensor<T> result(size);

        typename Tensor<T>::Iterator1 it(&result);
        for(int n3 = 0; n3 < n; n3++){
            for(int n2 = 0; n2 < n; n2++){
                for(int n1 = 0; n1 < n; n1++){
                    for(int n0 = 0; n0 < n; n0++){
                        T r = 0;
                        int l0,m0,s0,l1,m1,s1,l2,m2,s2,l3,m3,s3;
                        heis_number_to_indices(n0,l0,m0,s0);
                        heis_number_to_indices(n1,l1,m1,s1);
                        heis_number_to_indices(n2,l2,m2,s2);
                        heis_number_to_indices(n3,l3,m3,s3);

                        T coeff = mu_heis(l0, m0, s0, J0/Temp)*mu_heis(l1, m1, s1, J1/Temp)*mu_heis(l2, m2, s2, J2/Temp)*mu_heis(l3, m3, s3, J3/Temp);

                        double d1, d2, d3, d4, d5, d6, d7, d8;
                        d1 = (((m0-m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2+s3));
                        d2 = (((m0-m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2-s3));
                        d3 = (((m0-m1) == (m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1-s2-s3));
                        d4 = (((m0-m1) == -(m2+m3)) ? 1.:0.)*cos(M_PI/2.*(s0-s1+s2+s3));
                        d5 = (((m0+m1) == (m2-m3)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2+s3));
                        d6 = (((m0+m1) == (m3-m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2-s3));
                        d7 = (((m0+m1) == (m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1-s2-s3));
                        d8 = (((m0+m1) == -(m3+m2)) ? 1.:0.)*cos(M_PI/2.*(s0+s1+s2+s3));

                        coeff *= (d1+d2+d3+d4+d5+d6+d7+d8)*M_PI/4;

                        #pragma omp parallel for reduction(+:r) if(parallel)
                        for(int i = 0; i < N_theta; i++){
                            double theta = i*d_theta;
                            double x = cos(theta);
                            r += d_theta*sin(theta)*cos(theta)*exp(h/Temp*x)*cop.P(l0,m0,x)*cop.P(l1,m1,x)*cop.P(l2,m2,x)*cop.P(l3,m3,x);
                        }

                        r *= coeff;

                        result[std::vector<int64_t>{n0,n1,n2,n3}] = r;
                    }
                }
            }
        }
        return result;
    }

    double variables_separation_test(const double phi_1, const double phi_2, const double theta_1, const double theta_2, const double beta){
        double res = 0; double x1 = cos(theta_1);  double x2 = cos(theta_2);
        for(int l = 0; l <= l_max; l++){
            for(int m = 0; m <= l; m++){
                for(int s = 0; s <= 1; s++){
                    if(!((s == 1) && (m == 0))){
                        res += pow(mu_heis(l, m, s, beta),2)*cop.P(l,m,x1)*cos(m*phi_1+s*M_PI/2)*cop.P(l,m,x2)*cos(m*phi_2+s*M_PI/2);
                    }
                }
            }
        }
        return res;
    }
};

#endif //TENSORS_BUILD_HPP
