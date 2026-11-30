#ifndef COMPLEX_HPP
#define COMPLEX_HPP

#include <complex>
#include <type_traits>

template<typename T>
struct is_complex : std::false_type {};

template<typename T>
struct is_complex<std::complex<T>> : std::true_type {};

template<typename T>
inline constexpr bool is_complex_v = is_complex<T>::value;

template<typename T>
T conjugation(const T a){
    if constexpr (is_complex_v<T>) {
        return std::conj(a);
    }else{
        return a;
    }
}

template<typename T1, typename T2>
decltype(T1()*T2()) ab_star(const T1 a, const T2 b){
    return a*conjugation(b);
}

template<typename T>
std::complex<T> IU(){
    return std::complex<T>(0, 1);
}

template <typename T> struct real_of;

template <> struct real_of<float>{ using type = float;};
template <> struct real_of<double>{ using type = double;};
template <> struct real_of<std::complex<float>>{ using type = float;};
template <> struct real_of<std::complex<double>>{ using type = double;};

#endif //COMPLEX_HPP
