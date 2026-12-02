cmake_minimum_required(VERSION 3.20)
project(backtester LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for clangd / LSP

# Default to an optimized build for single-config generators when none is set,
# so benchmarks aren't accidentally measured in Debug (~10x slower, meaningless).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# --- Core math kernel (pure C++, no Python) ------------------------------
add_library(bsm
  cpp/src/pricing.cpp
  cpp/src/iv.cpp
)
target_include_directories(bsm PUBLIC cpp/include)
target_compile_features(bsm PUBLIC cxx_std_20)
if(NOT MSVC)
  target_compile_options(bsm PRIVATE -Wall -Wextra)
endif()

# --- Python extension (built under scikit-build-core, or when pybind11 found) -
if(DEFINED SKBUILD)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_bsm cpp/bindings/bindings.cpp)
  target_link_libraries(_bsm PRIVATE bsm)
  install(TARGETS _bsm DESTINATION backtester)
endif()

# --- C++ tests (standalone builds only, not inside the wheel build) -------
option(BSM_BUILD_TESTS "Build the C++ GoogleTest suite" ON)
if(BSM_BUILD_TESTS AND NOT DEFINED SKBUILD)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()

# --- C++ benchmarks (opt-in; fetches Google Benchmark) --------------------
option(BSM_BUILD_BENCHMARKS "Build the C++ Google Benchmark suite" OFF)
if(BSM_BUILD_BENCHMARKS AND NOT DEFINED SKBUILD)
  add_subdirectory(cpp/benchmarks)
endif()
