# Prefer an installed Google Benchmark; fall back to a pinned release.
find_package(benchmark QUIET)
if(NOT benchmark_FOUND)
  include(FetchContent)
  FetchContent_Declare(googlebenchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    URL_HASH SHA256=32131c08ee31eeff2c8968d7e874f3cb648034377dfc32a4c377fa8796d84981
  )
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googlebenchmark)
endif()

add_executable(bsm_bench bench_pricing.cpp)
target_link_libraries(bsm_bench PRIVATE bsm benchmark::benchmark_main)
