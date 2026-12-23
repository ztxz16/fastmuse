cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(fastmuse VERSION 0.1.0 LANGUAGES CXX CUDA)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_path(PCRE_INCLUDE pcre2.h REQUIRED)
find_path(RAPIDJSON_INCLUDE rapidjson/document.h REQUIRED)
find_library(PCRE NAMES pcre2-8 libpcre2-8.so.0 REQUIRED)
add_library(firewall OBJECT src/guard.cpp)
target_include_directories(firewall PUBLIC include)
target_link_libraries(firewall PUBLIC CUDA::cudart CUDA::cuda_driver)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/allocations.inc)
file(STRINGS src/allocations.inc guarded REGEX "^BLOCK_")
foreach(call IN LISTS guarded)
    string(REGEX REPLACE "^[^(]*[(]([^,]+),.*" "\\1" symbol "${call}")
    target_link_options(firewall INTERFACE -Wl,--wrap=${symbol})
endforeach()
target_link_options(firewall INTERFACE -Wl,-z,now)
add_library(fastmuse_core STATIC
    src/loader.cpp src/model_config.cpp src/tokenizer.cpp
)
target_include_directories(fastmuse_core PUBLIC include PRIVATE ${PCRE_INCLUDE})
target_include_directories(fastmuse_core SYSTEM PRIVATE ${RAPIDJSON_INCLUDE})
target_link_libraries(fastmuse_core
    PUBLIC CUDA::cudart CUDA::cublasLt
    PRIVATE OpenMP::OpenMP_CXX Threads::Threads ${PCRE}
)

# Link the object itself and propagate its linker options to embedding applications.
add_library(fastmuse_runtime INTERFACE)
target_link_libraries(fastmuse_runtime INTERFACE fastmuse_core firewall $<TARGET_OBJECTS:firewall>)
add_library(FastMuse::runtime ALIAS fastmuse_runtime)
