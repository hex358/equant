# Conjunction Detection Cuda Hybrid Version 
This tool is used to predict potential collisions between objects in space. Sample data for satellites can be found in the file `infile.csv`. 

## Hardware Requirements
- Nvidia GPU 2XXX or newer 
- At least 24gb of GPU memory (Depends on the number of satellites i.e. for 128000 Satellites 6gb of gpu memory is enough. See `-l` option in the usage section.)

## Usage
The application can be executed with the following arguments. All flags are optional:

| Flag | Description                                              | Example        |
|------|----------------------------------------------------------|----------------|
| `-h`   | Print help                                               | `-h`             |
| `-i`   | Input csv file with kepler data                          | `-i infile.csv`  |
| `-o`   | Output csv with the conjunctions                         | `-o outfile.csv` |
| `-t`   | Conjunction threshold in kilometers: 1 <= x <= 10        | `-t 2`           |
| `-s`   | Seconds to simulate: 1 <= x <= 10080                     | `-s 1800`        |
| `-l`   | Limit the amount of satellites that should be considered. Ensure you have enough gpu memory. | `-l 128000`      |

Run example
- Windows: `./conjunction_detection_cli.exe -l 128000`
- Linux: `./conjunction_detection_cli -l 128000`


## Build
The application has no special library requirements besides Cuda.

### Ubuntu 23.04
#### Requirements:
- Build Essential
- nvidia-cuda-toolkit - Cuda 11.3 or newer 
- CMake 3.21 or newer 

```bash
# Install build tools
apt update && apt install wget build-essential nvidia-cuda-toolkit -y

#Install cmake 3.21
wget https://cmake.org/files/v3.21/cmake-3.21.0-linux-x86_64.sh 
mkdir /opt/cmake
sh cmake-3.21.0-linux-x86_64.sh --prefix=/opt/cmake --skip-license
ln -s /opt/cmake/bin/cmake /usr/local/bin/cmake
cmake --version
```

#### Instructions:
- `mkdir build && cd build`
- `cmake .. && make`
- `chmod +x ./conjunction_detection_cli`

### Windows (Visual Studio)
#### Requirements:
- Windows 10 or newer 
- Visual Studio 2019 (MCSVC 14.29.30133) or newer 
- Cuda 11.3 (with visual studio extension) or newer 

#### Instructions:
- Open the solution file (*.sln) in Visual Studio
- Right click on the project in the solution explorer and click build

### Windows (CMake)
#### Requirements:
- Windows 10 or newer 
- MCSVC 14.29.30133 or newer 
- Cuda 11.3 or newer 
- CMake 3.21 or newer 

#### Instructions:
- `mkdir build && cd build`
- `cmake .. && cmake --build . --config Release`