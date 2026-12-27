#ifndef CONJUNCTION_DETECTION_CUDA_COPLANAR_ORBIT_CONJUNCTION_CUH
#define CONJUNCTION_DETECTION_CUDA_COPLANAR_ORBIT_CONJUNCTION_CUH

#include <cuda_runtime.h>

/// <summary>
/// Information about a conjunction within a time range
/// </summary>
struct ConjunctionTimeRange
{
	 __device__  ConjunctionTimeRange(
		 const unsigned spaceObject1Id, 
		 const unsigned spaceObject2Id, 
		 const float startTime,
		 const float endTime, 
		 const float spaceObject1TimeShift, 
		 const float spaceObject2TimeShift,
		 const bool isCoplanar)
		 : SpaceObject1Id(spaceObject1Id),
		   SpaceObject2Id(spaceObject2Id),
		   StartTime(startTime),
		   EndTime(endTime),
		   SpaceObject1TimeShift(spaceObject1TimeShift),
		   SpaceObject2TimeShift(spaceObject2TimeShift),
		   IsCoplanar(isCoplanar)
	 {
	 }

	/// <summary>
	/// Id of the first space object
	/// </summary>
	unsigned int SpaceObject1Id;
	
	/// <summary>
	/// Id of the second space object
	/// </summary>
	unsigned int SpaceObject2Id;
	
	/// <summary>
	/// Start time of the time interval to be examined
	/// </summary>
	float StartTime;
	
	/// <summary>
	/// End time of the time interval to be examined
	/// </summary>
	float EndTime;

	float SpaceObject1TimeShift;
	float SpaceObject2TimeShift;

	/// <summary>
	/// Determines if the conjunction is coplanar
	/// </summary>
	bool IsCoplanar;
};

#endif