#ifndef AITKEN_HPP
#define AITKEN_HPP

#include "math.h"
#include <vector>

/**
 * @brief Interpolation at x.
 */
template <typename TF, typename TA>
TF interpolation(const TF* G, const TA* X, int N, TA x){
    std::vector<TF> GG(N); GG[0] = G[0];
    for(int i = 0; i < N-1;i++){
        TA x1 = X[i]; TA x2 = X[i+1];
        GG[i] = (G[i+1]*(x-x1)+G[i]*(x2-x))/(x2-x1);
	}
	for(int step=2; step < N; step++){
		for(int i = 0; i < N-step;i++){
			TA x1 = X[i];
			TA x2 = X[i+step];
			GG[i] = (GG[i+1]*(x-x1)+GG[i]*(x2-x))/(x2-x1);
		}
	}
	return GG[0];
}

#endif
