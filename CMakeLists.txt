cmake_minimum_required(VERSION 3.16)
project(conv_bench CXX)

set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)
add_executable(conv_bench src/main.cpp src/conv.cpp src/gemm.cpp src/peak.cpp)
target_include_directories(conv_bench PRIVATE include)
target_compile_options(conv_bench PRIVATE -O3 -march=native -mprefer-vector-width=256 -Wall)
target_link_libraries(conv_bench PRIVATE OpenMP::OpenMP_CXX)
