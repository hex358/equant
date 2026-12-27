cmake_minimum_required(VERSION 3.21)
project(conjunction_detection_lib LANGUAGES CUDA CXX)
find_package(CUDAToolkit)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_FLAGS "-Wall -pedantic")
set(CMAKE_CUDA_FLAGS_DEBUG "-g -lineinfo")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_STANDARD 14)


file(GLOB SOURCE_FILES
    src/*.cu
    src/helper/*.cu
    src/kernels/*.cu
)

add_library(conjunction_detection_lib STATIC "${SOURCE_FILES}")
set_target_properties(conjunction_detection_lib PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON POSITION_INDEPENDENT_CODE TRUE CUDA_ARCHITECTURES "75")
target_include_directories(conjunction_detection_lib PUBLIC include src)
target_link_libraries(conjunction_detection_lib PUBLIC CUDA::cudart)

# Tests
project(conjunction_detection_cli LANGUAGES CXX)

file(GLOB SOURCE_FILES_TEST
        cli/*.cu
        cli/*.hpp
)
add_executable(conjunction_detection_cli ${SOURCE_FILES_TEST})

target_include_directories(conjunction_detection_cli PUBLIC
        include
        cli
)
target_link_libraries(conjunction_detection_cli conjunction_detection_lib)

