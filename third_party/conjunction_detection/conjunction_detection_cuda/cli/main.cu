#include "popl.hpp"
#include <vector>
#include "conjunction_detection_cuda/propagator.cuh"
#include "conjunction_detection_cuda/collision_detection.cuh"
#include "data_loader.hpp"
#include <regex>
#include <random>
#include <tuple>
#include <cstdio>

using namespace std;
using namespace popl;

int main(int argc, char** argv)
{
	std::string inputDataPath;
	std::string outDataPath;
	int thresholdKm;
	int secondsToSimulate;
	int maxSatellites;

	OptionParser op("Allowed options");
	auto helpOption = op.add<Switch>("h", "help", "Help message");
	auto inputDataPathOption = op.add<Value<string>>("i", "infile", "Filepath to satellite data csv", "infile.csv", &inputDataPath);
	auto outDataPathOption = op.add<Value<string>>("o", "outfile", "Filepath of the conjunction csv", "outfile.csv", &outDataPath);
	auto thresholdKmOption = op.add<Value<int>>("t", "threshold", "Threshold in KM: 1 < x < 10", 2, &thresholdKm);
	auto secondsToSimulateOption = op.add<Value<int>>("s", "seconds", "Seconds to simulate 1 < x < 10080", 1800, &secondsToSimulate);
	auto maxSatellitesOption = op.add<Value<int>>("l", "limit", "Max amount of satellites to consider", 99999999, &maxSatellites);
	op.parse(argc, argv);

	if (helpOption->is_set())
	{

		cout << op << std::endl;
		return 0;
	}
	
	std::cout << "Loading csv..." << std::endl;
	auto satelliteData = DataLoader::ImportTestData(inputDataPath);
	auto keplerianObjects = satelliteData.first;

	const auto reducedNumberOfSatellites = std::min(maxSatellites, static_cast<int>(keplerianObjects.size()));
	keplerianObjects.resize(reducedNumberOfSatellites);
	std::cout << "Will consider " << reducedNumberOfSatellites << " objects" << std::endl;

	auto mem = MemoryInitAlloc();

	std::vector<char> outputBuffer(4 * 1024 * 1024);
	std::ofstream outfile;
	outfile.rdbuf()->pubsetbuf(outputBuffer.data(), outputBuffer.size());
	outfile.open(outDataPath, std::ios_base::trunc);
	outfile << "SpaceObject1Idx;MeanAnomalySpaceObject1;TrueAnomalySpaceObject1;CartesianCoordinatesXSpaceObject1;CartesianCoordinatesYSpaceObject1;CartesianCoordinatesZSpaceObject1;CartesianCoordinatesVXSpaceObject1;CartesianCoordinatesVYSpaceObject1;CartesianCoordinatesVZSpaceObject1;SpaceObject2Idx;MeanAnomalySpaceObject2;TrueAnomalySpaceObject2;CartesianCoordinatesXSpaceObject2;CartesianCoordinatesYSpaceObject2;CartesianCoordinatesZSpaceObject2;CartesianCoordinatesVXSpaceObject2;CartesianCoordinatesVYSpaceObject2;CartesianCoordinatesVZSpaceObject2;Seconds;EuclideanDistance\n";

	std::cout << "Begin conjunction detection..." << std::endl;
	auto conjunctionResult = DetectCollisionsWithTrace(
		mem,
		keplerianObjects.data(),
		keplerianObjects.size(),
		secondsToSimulate,
		thresholdKm	,
		LOGLEVEL_INFO);

	std::cout << "Saving results and printing trace..." << std::endl;
	auto conjunctionsPtr = std::get<0>(conjunctionResult);
	auto conjunctionCount = std::get<1>(conjunctionResult);
	
	auto trace = std::get<2>(conjunctionResult);
	for (auto& e : trace)
	{
		auto key = e.first;
		auto time = e.second;
		auto currentLine =  key + " = " + std::to_string(time);
		std::cout << currentLine << std::endl;
	}
		
	for (int i = 0; i < conjunctionCount; i++)
	{
		const auto conjunctionElement = conjunctionsPtr[i];
		char currentLine[1024];
		const int currentLineLength = std::snprintf(
			currentLine,
			sizeof(currentLine),
			"%u;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;%u;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;%.6f;\n",
			conjunctionElement.SpaceObject1Id,
			conjunctionElement.MeanAnomalySpaceObject1,
			conjunctionElement.TrueAnomalySpaceObject1,
			conjunctionElement.CartesianCoordinatesSpaceObject1.X,
			conjunctionElement.CartesianCoordinatesSpaceObject1.Y,
			conjunctionElement.CartesianCoordinatesSpaceObject1.Z,
			conjunctionElement.CartesianCoordinatesSpaceObject1.VX,
			conjunctionElement.CartesianCoordinatesSpaceObject1.VY,
			conjunctionElement.CartesianCoordinatesSpaceObject1.VZ,
			conjunctionElement.SpaceObject2Id,
			conjunctionElement.MeanAnomalySpaceObject2,
			conjunctionElement.TrueAnomalySpaceObject2,
			conjunctionElement.CartesianCoordinatesSpaceObject2.X,
			conjunctionElement.CartesianCoordinatesSpaceObject2.Y,
			conjunctionElement.CartesianCoordinatesSpaceObject2.Z,
			conjunctionElement.CartesianCoordinatesSpaceObject2.VX,
			conjunctionElement.CartesianCoordinatesSpaceObject2.VY,
			conjunctionElement.CartesianCoordinatesSpaceObject2.VZ,
			conjunctionElement.Seconds,
			conjunctionElement.EuclideanDistance);
		outfile.write(currentLine, currentLineLength);
	}

	free(std::get<0>(conjunctionResult));
	outfile.close();

	std::cout << "Done!" << std::endl;
}
