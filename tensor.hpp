#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <algorithm>
#include <cstdint>
#include <set>
#include "ctime"
#include <iostream>
#include <map>
#include "complex.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

int64_t VECT_PROD(const std::vector<int64_t> & v){
    int64_t res = 1;
    for(int i = 0, sz = v.size(); i < sz; i++){
        res *= v[i];
    }
    return res;
}

template <typename T>
void print_vec(const std::vector<T> & v){
    for(int i=0, sz = v.size(); i < sz; i++){
        std::cout << v[i] << " ";
    }
    std::cout << "\n";
}

int64_t pos2off(const std::vector<int64_t> & v, const std::vector<int64_t> & mul, int D){
    int64_t res = 0;
    for(int i = 0; i < D; i++){
        res += v[i]*mul[i];
    }
    return res;
}

std::vector<int64_t> off2pos(int64_t off, const std::vector<int64_t> & size, int D){
    std::vector<int64_t> res(D);
    for(int i = 0; i < D; i++){
        int64_t num = off%size[i];
        res[i] = num;
        off-=num;
        off /= size[i];
    }
    return res;
}

//вектора glue1, glue2 должны быть сортированы по возрастанию
std::vector<int> glue_vectors(const std::vector<int> & glue1, const std::vector<int> & v1, const std::vector<int> & glue2, const std::vector<int> & v2){
    int n1 = v1.size(); int n2 = v2.size(); 
    int g1 = glue1.size(); int g2 = glue2.size();
    std::vector<int> res;
    int count1 = 0; int count2 = 0;
    for(int i = 0; i < n1; i++){
        bool b;
        if(count1 < g1){
            if(i != glue1[count1]){
                b = false;
            }else{
                b = true;
            }
        }else{
            b = false;
        }

        if(!b){
            res.push_back(v1[i]);
        }else{
            count1++;
        }
    }
    for(int i = 0; i < n2; i++){
        bool b;
        if(count2 < g2){
            if(i != glue2[count2]){
                b = false;
            }else{
                b = true;
            }
        }else{
            b = false;
        }

        if(!b){
            res.push_back(v2[i]);
        }else{
            count2++;
        }
    }
    return res;
}

template <typename T>
class Tensor{
    std::vector<T> data;
    int D = 0;
    int64_t sz;
    std::vector<int64_t> size;
    std::vector<int64_t> mul;
    std::vector<int> marks;

    template <typename U> friend class Tensor;
public:
    Tensor<T> & operator = (const Tensor<T> & t){
        data = t.data; D = t.D; sz = t.sz; size = t.size; mul = t.mul; marks = t.marks;
        return *this;
    }

    template <typename U>
    Tensor<T> & operator = (const Tensor<U> & t){
        D = t.D; sz = t.sz; size = t.size; mul = t.mul; marks = t.marks;
        data.resize(sz);
        for(int64_t i = 0; i < sz; i++){
            data[i] = static_cast<T>(t[i]);
        }
        return *this;
    }

    template <typename U>
    Tensor(const Tensor<U> & A){
        *this = A;
    }

    template <typename U> Tensor<T> & operator *=(const U a);

    Tensor(const std::vector<int64_t> & size_){
        init(size_);
    }

    Tensor(){
        std::vector<int64_t> size_;
        init(size_);
    }

    void init(const std::vector<int64_t> & size_, bool mem_init=true){
        D = size_.size();
        if(D < 0){ 
            throw std::invalid_argument("D should be positive\n");
        }
        size.resize(D); mul.resize(D);
        sz = 1; 
        for(int64_t i = 0; i < D; i++){
            size[i] = size_[i];
            sz *= size[i];
            if(i > 0){
                mul[i] = mul[i-1]*size[i-1];
            }else{
                mul[0] = 1;
            }
        }
        if(mem_init){
            data.resize(sz);
        }
        marks.resize(D);
    }
    T& operator [](const std::vector<int64_t> & v){ return data[pos2off(v, mul, D)]; }
    T operator [](const std::vector<int64_t> & v) const{ return data[pos2off(v, mul, D)]; } 

    T& operator [](int64_t off_){ return data[off_]; }
    T operator [](int64_t off_) const{ return data[off_]; } 

    int get_D() const { return D; }
    void print_size() const {
        std::cout << "size = ";
        for(int i = 0; i < D; i++){
            std::cout << size[i] << " ";
        }
        std::cout << "\n";
    }
    std::vector<int64_t> get_size() const { return size; }
    std::vector<int64_t> get_mul() const { return mul; }
    int64_t get_sz() const { 
        return sz; 
    }
    void set_mark(int index, int mark){ 
        if(index < 0 || index >= D) throw std::invalid_argument("index is out of range\n");
        marks[index] = mark; 
    }
    std::vector<int> get_marks() const{ return marks; }

    int mark_to_ind(int mark_){
        int res = 0;
        for(int i = 0; i < D; i++){
            if(mark_ == marks[i]){
                res = i;
                break;
            }
        }
        return res;
    }

    double FROB_NORM() const{
        double res = 0;
        for(int64_t off = 0; off < sz; off++){
            T val = data[off];
            if constexpr (is_complex_v<T>){
                res += std::real(ab_star(val,val));
            }else{
                res += ab_star(val,val);
            }
        }
        return sqrt(res);
    }

    void complex_conj(){
        if constexpr (is_complex_v<T>){
            for(int64_t i = 0; i < sz; i++){
                data[i] = std::conj(data[i]);
            }
        }   
    }
    
    void rebuild_with_permutation(std::vector<int> perm_){
        int sz_ = perm_.size();
        if(sz_ != D) throw std::invalid_argument("perm_.size() != D\n");
        std::vector<int> perm_sorted = perm_;
        std::sort(perm_sorted.begin(), perm_sorted.end());
        for(int i = 0; i < D; i++){
            if(perm_sorted[i] != i){
                throw std::invalid_argument("perm_sorted[i] != i\n");
            }
        }

        Tensor<T> new_tensor = *this;
        std::vector<int64_t> new_size(D);
        for(int i = 0; i < D; i++){
            new_size[perm_[i]] = size[i];
        }
        new_tensor.init(new_size);
        
        for(int i = 0; i < D; i++){
            new_tensor.set_mark(perm_[i], marks[i]);
        }

        Iterator1 it(this);
        for(int64_t off=0; off < sz; off++){
            std::vector<int64_t> v = it.get_pos();
            std::vector<int64_t> w(D);
            for(int i = 0; i < D; i++){
                w[perm_[i]] = v[i];
            }
            new_tensor[w] = this->operator[](v);
            it.next_pos();
        }
        *this = new_tensor;
    }

    void renumber_in_increasing_order_of_marks(){
        std::vector<int> perm(D); for (int i = 0; i < D; ++i) perm[i] = i; std::vector<int> marks_ = marks; 
        for(int i = 0; i < D-1; i++){
            int j_min = i; int val_min = marks_[i]; int p_i = perm[i];
            for(int j = i+1; j < D; j++){
                int val = marks_[j];
                if(val < val_min){
                    j_min = j; val_min = val;
                }
            }
            if(j_min != i){
                perm[i] = perm[j_min]; perm[j_min] = p_i;
                marks_[j_min] = marks_[i]; marks_[i] = val_min; 
            }
        }
        std::vector<int> perm_necessary(D);
        for(int i = 0; i < D; i++){
            for(int j = 0; j < D; j++){
                if(i == perm[j]){
                    perm_necessary[i] = j;
                    break;
                }
            }
        }
        rebuild_with_permutation(perm_necessary);
    }

    void add_formal_index(int mark=0){
        size.push_back(1);
        marks.push_back(mark);
        if(D == 0){
            mul.push_back(1);
        }else{
            mul.push_back(mul[D-1]);
        }
        D++;
    }

    void remove_formal_index(){
        if(D == 0) throw std::runtime_error("remove_formal_index: D = 0");
        if (size[D-1] != 1) throw std::runtime_error("remove_formal_index: last dimension must have size 1");
        std::vector<int64_t> size_(D-1);
        std::vector<int> marks_(D-1);
        std::vector<int64_t> mul_(D-1);
        for(int i = 0; i < D-1; i++){
            size_[i] = size[i];
            marks_[i] = marks[i];
            mul_[i] = mul[i]; 
        }
        size = size_;
        marks = marks_;
        mul = mul_;
        D--;
    }

    template <typename U>
    void fill_data(const U* t, const int64_t sz_, const std::map<int, int64_t> & fixed, const std::vector<int> & order){
        std::vector<int64_t> w(D);
        for(std::pair<int,int64_t> p : fixed){
            w[p.first] = p.second;
        }
        
        typename Tensor<T>::Iterator2 it(this, order); 
        it.set_pos(w);
        for(int64_t i = 0; i < sz_; i++){
            this->operator[](it.get_off()) = t[i];
            it.next_pos();
        }
    }

    Tensor<T> get_slice(std::map<int,int64_t> m)const{
        std::vector<int> order;
        std::vector<int64_t> new_size; 
        std::vector<int64_t> w(D);
        for(int i = 0; i < D; i++){
            bool find = false;
            for(std::pair<int,int64_t> p : m){
                if(p.first == i){
                    find = true;
                    w[i] = p.second;
                    break;
                }
            }
            if(!find){
                order.push_back(i);
                new_size.push_back(size[i]);
            }
        }
        Tensor<T> result(new_size);
        typename Tensor<T>::Iterator2 it(this, order);
        it.set_pos(w);
        int64_t sz_ = result.get_sz();
        for(int64_t i = 0; i < sz_; i++){
            result[i] = this->operator[](it.get_off());
            it.next_pos();
        }
        return result;
    }

    template<typename Derived>
    class IteratorBase {
    protected:
        int64_t off=0;
        std::vector<int64_t> w;
        int D;
        const Tensor<T>* tensor = nullptr;
        std::vector<int64_t> size;
        std::vector<int64_t> mul;
    public:
        void next_pos(){
            static_cast<Derived*>(this)->next_pos_impl(); 
        }

        IteratorBase(const Tensor<T>* tensor_) : tensor(tensor_) {
            D = tensor->get_D();
            w.resize(D);
            size = tensor->get_size();
            mul = tensor->get_mul();
        }

        const std::vector<int64_t> & get_pos() const {
            return w; 
        }

        const std::vector<int64_t> & get_size() const {
            return size;
        }

        int64_t get_off(){
            return off;
        }

        void set_pos(std::vector<int64_t> pos){
            w = pos;
            off = pos2off(pos, mul, D);
        }

        void set_pos(int64_t pos){
            off = pos;
            w = off2pos(off, size, D);
        }
    };

    class Iterator1 : public IteratorBase<Iterator1> {
    private:
        using Base = IteratorBase<Iterator1>;
        using Base::w;
        using Base::off;
        using Base::size;
        using Base::D;
    public:
        using Base::Base;
        void next_pos_impl(){
            for(int i = 0; i < D; i++){
                if(w[i] < size[i]-1){
                    w[i]++;
                    break;
                }else{
                    w[i] = 0;
                }
            }
            off++;
        }
    };

    class Iterator2 : public IteratorBase<Iterator2> {
    protected:
        using Base = IteratorBase<Iterator2>;
        using Base::w;
        using Base::off;
        using Base::size;
        using Base::D;
        std::vector<int64_t> mul;
        using Base::tensor;

        std::vector<int64_t> size1;
        std::vector<int> mask1;
        int D1=0;

        std::vector<int64_t> size2;
        std::vector<int> mask2;
        int D2=0;

        std::vector<int64_t> size3;
        std::vector<int> mask3;
        int D3=0;

        void init_with_order(const std::vector<int> & ind1, const std::vector<int> & ind2, const std::vector<int> & ind3){
            D1 = ind1.size(); D2 = ind2.size(); D3 = ind3.size();
            mask1.resize(D1); mask2.resize(D2); mask3.resize(D3);
            size1.resize(D1); size2.resize(D2); size3.resize(D3);
            for(int i = 0; i < D1; i++){
                mask1[i] = ind1[i];
                size1[i] = size[ind1[i]];
            }
            for(int i = 0; i < D2; i++){
                mask2[i] = ind2[i];
                size2[i] = size[ind2[i]];
            }
            for(int i = 0; i < D3; i++){
                mask3[i] = ind3[i];
                size3[i] = size[ind3[i]];
            }
            mul = tensor->get_mul();
        }

        void init_with_order(const std::vector<int> & ind1, const std::vector<int> & ind2){
            D1 = ind1.size(); D2 = ind2.size();
            D3 = D-D1-D2; std::vector<int> other_ind(D);
            mask1.resize(D1); mask2.resize(D2); 
            size1.resize(D1); size2.resize(D2); 
            for(int i = 0; i < D1; i++){
                mask1[i] = ind1[i];
                size1[i] = size[ind1[i]];
                other_ind[ind1[i]] = 1;
            }
            for(int i = 0; i < D2; i++){
                mask2[i] = ind2[i];
                size2[i] = size[ind2[i]];
                other_ind[ind2[i]] = 1;
            }
            if(D3 > 0){
                for(int i = 0; i < D; i++){
                    if(other_ind[i] == 0){
                        mask3.push_back(i);
                        size3.push_back(size[i]);
                    }
                }
            }
            mul = tensor->get_mul();
        }

        void init_with_order(const std::vector<int> & ind1){
            D1 = ind1.size(); D2 = D-D1; D3 = 0;
            std::vector<int> other_ind(D);
            mask1.resize(D1); 
            size1.resize(D1);
            for(int i = 0; i < D1; i++){
                mask1[i] = ind1[i];
                size1[i] = size[ind1[i]];
                other_ind[ind1[i]] = 1;
            }
            if(D2 > 0){
                for(int i = 0; i < D; i++){
                    if(other_ind[i] == 0){
                        mask2.push_back(i);
                        size2.push_back(size[i]);
                    }
                }
            }
            mul = tensor->get_mul();
        }
    public:
        using IteratorBase<Iterator2>::IteratorBase;
        Iterator2 (const Tensor<T>* tensor_, const std::vector<int> & ind) : IteratorBase<Iterator2>(tensor_) {
           init_with_order(ind);
        }

        Iterator2 (const Tensor<T>* tensor_, const std::vector<int> & ind1, const std::vector<int> & ind2) : IteratorBase<Iterator2>(tensor_) {
           init_with_order(ind1, ind2);
        }

        Iterator2 (const Tensor<T>* tensor_, const std::vector<int> & ind1, const std::vector<int> & ind2, const std::vector<int> & ind3) : IteratorBase<Iterator2>(tensor_) {
           init_with_order(ind1, ind2, ind3);
        }

        void next_pos_impl(){
            for(int i = 0; i < D1; i++){
                if(w[mask1[i]] < size1[i]-1){
                    w[mask1[i]]++;
                    off += mul[mask1[i]];
                    break;
                }else{
                    off -= (size1[i]-1)*mul[mask1[i]];
                    w[mask1[i]] = 0;
                }
            }
        }

        void next_pos2(){
            for(int i = 0; i < D2; i++){
                if(w[mask2[i]] < size2[i]-1){
                    w[mask2[i]]++;
                    off += mul[mask2[i]];
                    break;
                }else{
                    off -= (size2[i]-1)*mul[mask2[i]];
                    w[mask2[i]] = 0;
                }
            }
        }

        void next_pos3(){
            for(int i = 0; i < D3; i++){
                if(w[mask3[i]] < size3[i]-1){
                    w[mask3[i]]++;
                    off += mul[mask3[i]];
                    break;
                }else{
                    off -= (size3[i]-1)*mul[mask3[i]];
                    w[mask3[i]] = 0;
                }
            }
        }

        const std::vector<int64_t> & get_size1() const{
            return size1;
        }

        const std::vector<int64_t> & get_size2() const{
            return size2;
        }

        const std::vector<int64_t> & get_size3() const{
            return size3;
        }
    };

    class Iterator3 : public Iterator2{
    protected:
        using Iterator2::w;
        using Iterator2::off;
        using Iterator2::size;
        using Iterator2::D;

        using Iterator2::mul;
        using Iterator2::init_with_order;

        std::vector<int> mask1, mask2, size1, size2;
        int D1, D2;
    public:
        Iterator3 (const Tensor<T>* tensor_, const std::vector<int> & v1, const std::vector<int> & v2) : Iterator2(tensor_) {
            D1 = v1.size(); D2 = v2.size();
            std::vector<int> fixed_indices_;
            for(int i = 0; i < D; i++){
                int count1 = std::count(v1.begin(), v1.end(), i);
                int count2 = std::count(v2.begin(), v2.end(), i);
                if((count1 == 0) && (count2 == 0)){
                    fixed_indices_.push_back(i);
                }
            }

            mask1.resize(D1); mask2.resize(D2);
            size1.resize(D1); size2.resize(D2);
            for(int i = 0; i < D1; i++){
                mask1[i] = v1[i]; 
                size1[i] = size[v1[i]];
            }
            for(int i = 0; i < D2; i++){
                mask2[i] = v2[i]; 
                size2[i] = size[v2[i]];
            }
            init_with_order(fixed_indices_);
        }

        void next_pos_for_pair(){
            for(int i = 0; i < D1; i++){
                if(w[mask1[i]] < size1[i]-1){
                    w[mask1[i]]++;
                    off += mul[mask1[i]];
                    break;
                }else{
                    w[mask1[i]] = 0; 
                    off -= (size1[i]-1)*mul[mask1[i]];
                }
            }
            for(int i = 0; i < D2; i++){
                if(w[mask2[i]] < size2[i]-1){
                    w[mask2[i]]++;
                    off += mul[mask2[i]];
                    break;
                }else{
                    w[mask2[i]] = 0; 
                    off -= (size2[i]-1)*mul[mask2[i]];
                }
            }
        }   
    };
};

template <typename T> 
template <typename U>
Tensor<T> & Tensor<T>::operator *=(const U a){
    for(int64_t i = 0; i < sz; i++){
        data[i] *= a;
    }
    return *this;
}

template <typename T>
void join_indices(const Tensor<T> & t, Tensor<T> & result, std::vector<std::vector<int>> new_indices){
    int D_new = new_indices.size();
    std::vector<int64_t> size_new(D_new);
    std::vector<int64_t> size = t.get_size();
    int D = result.get_D();
    std::vector<int> order;
    for(int i = 0; i < D_new; i++){
        size_new[i] = 1;
        for(int j = 0; j < new_indices[i].size(); j++){
            size_new[i] *= size[new_indices[i][j]];
            order.push_back(new_indices[i][j]);
        }
    }
    result = Tensor<T>(size_new);
    typename Tensor<T>::Iterator2 it(&t, order);
    int64_t sz = VECT_PROD(size);
    for(int64_t i = 0; i < sz; i++){
        result[i] = t[it.get_off()];
        it.next_pos();
    }
}

template <typename T>
inline Tensor<T> tensor_convolution(const Tensor<T> & t, const std::vector<int> & v1, const std::vector<int> & v2){
    int n1 = v1.size(); int n2 = v2.size(); int m = t.get_D();
    std::vector<int> table(m-n1-n2);
    std::vector<int64_t> size;
    std::vector<int64_t> t_size = t.get_size();
    std::vector<int> v3;

    int64_t op1{1}; int64_t op2{1};
    for(int i = 0; i < n1; i++){
        v3.push_back(v1[i]);
        op1 *= t_size[v1[i]];
    }

    for(int i = 0; i < n2; i++){
        v3.push_back(v2[i]);
        op2 *= t_size[v2[i]];
    }

    if(op1 != op2){
        throw std::invalid_argument("The sizes don't match!\n");
    }

    std::vector<int> v3_sorted = v3;
    std::sort(v3_sorted.begin(), v3_sorted.end());
    int count = 0; int count1 = 0;
    for(int i = 0; i < m; i++){
        bool b;
        if(count < n1+n2){
            if(i != v3_sorted[count]){
                b = false;
            }else{
                b = true;
            }
        }else{
            b = false;
        }

        if(!b){
            table[count1++] = i;
            size.push_back(t_size[i]);
        }else{
            count++;
        }
    }
    
    Tensor<T> t1; t1.init(size); 
    std::vector<int> marks = t.get_marks();
    for(int i = 0; i < m-n1-n2; i++){
        t1.set_mark(i, marks[table[i]]);
    }

    typename Tensor<T>::Iterator3 it(&t, v1, v2);
    int64_t sz_ = t1.get_sz(); 
    for(int64_t off = 0; off < sz_; off++){
        T & sum = t1[off];
        sum = 0;
        for(int64_t off1 = 0; off1 < op1; off1++){
            sum += t[it.get_off()];
            it.next_pos_for_pair();
        }
        it.next_pos();
    }
    return t1;
}

template <typename T1, typename T2>
Tensor<decltype(T1()+T2())> operator + (const Tensor<T1> & t1, const Tensor<T2> & t2){
    if (t1.get_size() != t2.get_size()) throw std::invalid_argument("Tensor sizes mismatch in operator+");
    Tensor<decltype(T1()+T2())> res;
    res.init(t1.get_size());
    int64_t sz = res.get_sz();
    for(int64_t i = 0; i < sz; i++){
        res[i] = t1[i]+t2[i];
    }
    return res;
}

template <typename T1, typename T2>
Tensor<decltype(T1()-T2())> operator - (const Tensor<T1> & t1, const Tensor<T2> & t2){
    if (t1.get_size() != t2.get_size()) throw std::invalid_argument("Tensor sizes mismatch in operator+");
    Tensor<decltype(T1()-T2())> res;
    res.init(t1.get_size());
    int64_t sz = res.get_sz();
    for(int64_t i = 0; i < sz; i++){
        res[i] = t1[i]-t2[i];
    }
    return res;
}

template <typename T1, typename T2>
Tensor<decltype(T1()*T2())> operator * (const Tensor<T1> & t, T2 a){
    Tensor<decltype(T1()*T2())> res;
    res.init(t.get_size());
    int64_t sz = res.get_sz();
    for(int64_t i = 0; i < sz; i++){
        res[i] = t[i]*a;
    }
    return res;
}

template <typename T1, typename T2>
Tensor<decltype(T1()/T2())> operator / (const Tensor<T1> & t, T2 a){
    Tensor<decltype(T1()*T2())> res;
    return t*(1./a);
}

#endif //TENSOR_HPP
