#include "tensors_build.hpp"

int main(){
  heis_2D<double> h2D;
  int l_max = 2;
  h2D.init(l_max, 500);
  double J = 1;
  double H = 0.1;
  double Temp = 0.8;
  Tensor<double> t0 = h2D.heis_2D_tensor4(J, J, J, J, H, Temp);
  
  //==================================================================================
  // В функции ниже генерятся боковые тензоры (первый -border_tensors[0] и последний -border_tensors[1])
  // В тензоре порядок индексов таков (в обозначениях индексов в тензорном поезде):
  //  0 alpha_k
  //  1 i_k (строка)
  //  2 alpha_{k-1}      
  //  3 j_k (столбец)
  //
  // Для самого первого тензора - то же самое, только alpha_0 пробегает только одно значение 0. Для самого последнего тензора alpha_d также пробегает одно значение.
  //
  //
  //
  //
  //
  std::vector<Tensor<double>> border_tensors = h2D.heis_2D_tensor3(J, J, J, H, Temp);

  int n = (l_max+1)*(l_max+1);
  for(int i = 0; i < n*n*n*n; i++){
    std::cout << t0[i] << "\n";
  }
  return 0;
}
