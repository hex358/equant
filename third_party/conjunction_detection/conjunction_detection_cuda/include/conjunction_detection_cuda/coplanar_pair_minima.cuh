#ifndef CONJUNCTION_DETECTION_CUDA_COPLANAR_MINIMA_PAIR_CUH
#define CONJUNCTION_DETECTION_CUDA_COPLANAR_MINIMA_PAIR_CUH

#include <cuda_runtime.h>

/// <summary>
/// Hashmap Element to find a minima
/// </summary>
struct CoplanarMinimaPair
{
	/// <summary>
	/// Hashmap key
	/// </summary>
	unsigned long long Key;

	/// <summary>
	/// Combined representation of distance in 32bit and time in 32bit s.t. a atomic minimum operation can be performed
	/// </summary>
	unsigned long long DistanceAndTime;
};

#endif