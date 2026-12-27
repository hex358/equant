#ifndef NATIVE_CONJUNCTION_DETECTION_GOLD_DATA_LOADER_H
#define NATIVE_CONJUNCTION_DETECTION_GOLD_DATA_LOADER_H

#include <conjunction_detection_cuda/keplerian_coordinates.cuh>
#include <vector>
#include <fstream>
#include <string>

class DataLoader {
public:
    static std::pair<std::vector<SpaceObjectOrbitInformation>, std::vector<int>> ImportTestData(std::string filename) {
        std::ifstream file(filename);
        std::string delimiter = ",";

        std::vector<SpaceObjectOrbitInformation> result;
        std::vector<int> ids;


        int lineNumber = 0;
        if (file.is_open()) {
            std::string line;
            while (std::getline(file, line)) {
                // Skip first line header
                if (lineNumber == 0) {
                    lineNumber += 1;
                    continue;
                }

                // Parse line
                double keplerValues[8];
                int tokenNumber = 0;
                int satId = 0;

                size_t pos = 0;
                std::string token;
                while ((pos = line.find(delimiter)) != std::string::npos) {
                    // Skip parameter: pandas id and n
                    if (tokenNumber == 0) {
                        tokenNumber += 1;
                        line.erase(0, pos + delimiter.length());
                        continue;
                    }

                    token = line.substr(0, pos);
                    keplerValues[tokenNumber - 1] = std::stod(token);
                    tokenNumber += 1;

                    line.erase(0, pos + delimiter.length());
                }

                satId = static_cast<int>(std::stod(line));
                ids.push_back(satId);

                result.emplace_back(
                    keplerValues[0],
                    keplerValues[1],
                    keplerValues[2],
                    keplerValues[3],
                    keplerValues[4],
                    keplerValues[5],
                    0,
                    1,
                    -1
                );

                lineNumber += 1;
            }
            file.close();
        }

        return std::make_pair(result, ids);
    }
};


#endif //NATIVE_CONJUNCTION_DETECTION_GOLD_DATA_LOADER_H
