# Prefer an installed GoogleTest; fall back to fetching a pinned release.
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(bsm_tests
  test_pricing.cpp
  test_greeks.cpp
  test_iv.cpp
)
target_link_libraries(bsm_tests PRIVATE bsm GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(bsm_tests)
