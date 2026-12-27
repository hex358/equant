#ifndef CONJUNCTION_DETECTION_CUDA_CONFIGURATION_MANAGEMENT
#define CONJUNCTION_DETECTION_CUDA_CONFIGURATION_MANAGEMENT

#include "memory_management.cuh"

struct Configuration
{
	
};

void CreateConfiguration(SimpleCudaMemoryPool* memory, int numberOfObjects, int secondsToPropagate);

#endif 
