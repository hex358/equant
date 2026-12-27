#ifndef CONJUNCTION_DETECTION_CUDA_SPACE_OBJECT_DISTANCE_PAIR_CUH
#define CONJUNCTION_DETECTION_CUDA_SPACE_OBJECT_DISTANCE_PAIR_CUH

#include <cuda_runtime.h>
#include <conjunction_detection_cuda/cartesian_coordinates.cuh>

/// <summary>
/// Represents a conjunction
/// </summary>
struct SpaceObjectConjunction
{
	SpaceObjectConjunction() = default;

	__device__ SpaceObjectConjunction(const double mean_anomaly_space_object1, const double true_anomaly_space_object1,
		const CartesianVelocityCoordinates cartesian_coordinates_space_object1, const double mean_anomaly_space_object2,
		const double true_anomaly_space_object2, const CartesianVelocityCoordinates cartesian_coordinates_space_object2,
		const double seconds, const double euclidean_distance)
		: MeanAnomalySpaceObject1(mean_anomaly_space_object1),
		TrueAnomalySpaceObject1(true_anomaly_space_object1),
		CartesianCoordinatesSpaceObject1(cartesian_coordinates_space_object1),
		MeanAnomalySpaceObject2(mean_anomaly_space_object2),
		TrueAnomalySpaceObject2(true_anomaly_space_object2),
		CartesianCoordinatesSpaceObject2(cartesian_coordinates_space_object2),
		Seconds(seconds),
		EuclideanDistance(euclidean_distance)
	{
	}

	/// <summary>
	/// Id of the first space object involved in the conjunction
	/// </summary>
	unsigned int SpaceObject1Id;

	/// <summary>
	/// Mean anomaly of the first space object involved in the conjunction
	/// </summary>
	double MeanAnomalySpaceObject1;

	/// <summary>
	/// True anomaly of the first space object involved in the conjunction
	/// </summary>
	double TrueAnomalySpaceObject1;

	/// <summary>
	/// State vector of the first space object involved in the conjunction
	/// </summary>
	CartesianVelocityCoordinates CartesianCoordinatesSpaceObject1;

	/// <summary>
	/// Id of the second space object involved in the conjunction
	/// </summary>
	unsigned int SpaceObject2Id;

	/// <summary>
	/// Mean anomaly of the second space object involved in the conjunction
	/// </summary>
	double MeanAnomalySpaceObject2;

	/// <summary>
	/// True anomaly of the second space object involved in the conjunction
	/// </summary>
	double TrueAnomalySpaceObject2;

	/// <summary>
	/// State vector of the second space object involved in the conjunction
	/// </summary>
	CartesianVelocityCoordinates CartesianCoordinatesSpaceObject2;

	/// <summary>
	/// Time of the conjunction in seconds
	/// </summary>
	double Seconds;

	/// <summary>
	/// Euclidean distance between the two space objects
	/// </summary>
	double EuclideanDistance;

	/// <summary>
	/// Indicator if the space objects are coplanar
	/// </summary>
	bool IsCoplanar;
};


#endif 
