// Google Benchmark micro-suite for the BSM kernel (pure C++, no Python).
//
// This isolates the kernel's raw compute cost from the pybind11 marshalling
// measured in backtester.bench. Comparing the two localizes where time goes:
// if the pure-C++ batch throughput here far exceeds the pybind batch
// throughput, the overhead is in the Python boundary, not the math.
//
// Build Release (the root CMake defaults to it); Debug numbers are meaningless.

#include <benchmark/benchmark.h>

#include <cstdint>
#include <random>
#include <vector>

#include "bsm/iv.hpp"
#include "bsm/pricing.hpp"

namespace {

constexpr double K = 100.0;
constexpr double T = 30.0 / 252.0;
constexpr double IV = 0.20;

// Single price-only evaluation. DoNotOptimize(S) forces S to be treated as
// unknown so the compiler can't constant-fold the whole call away.
void BM_PriceScalar(benchmark::State& state) {
  double S = 100.0;
  for (auto _ : state) {
    benchmark::DoNotOptimize(S);
    benchmark::DoNotOptimize(
        bsm::price(S, K, T, IV, 0.0, 0.0, bsm::OptionType::Call));
  }
}
BENCHMARK(BM_PriceScalar);

// Single price + all Greeks — what the engine actually calls per cell.
void BM_PriceAllScalar(benchmark::State& state) {
  double S = 100.0;
  for (auto _ : state) {
    benchmark::DoNotOptimize(S);
    auto r = bsm::price_all(S, K, T, IV, 0.0, 0.0, bsm::OptionType::Call);
    benchmark::DoNotOptimize(r);
  }
}
BENCHMARK(BM_PriceAllScalar);

// One implied-vol inversion (safeguarded Newton + bisection fallback).
void BM_ImpliedVol(benchmark::State& state) {
  const double target =
      bsm::price(100.0, K, T, IV, 0.0, 0.0, bsm::OptionType::Call);
  for (auto _ : state) {
    benchmark::DoNotOptimize(target);
    auto iv = bsm::implied_volatility(target, 100.0, K, T, 0.0, 0.0,
                                      bsm::OptionType::Call);
    benchmark::DoNotOptimize(iv);
  }
}
BENCHMARK(BM_ImpliedVol);

// Pure-C++ batch throughput: price N options in a tight loop. Directly
// comparable to the pybind/NumPy pricings/s in backtester.bench.
void BM_PriceAllBatch(benchmark::State& state) {
  const int64_t n = state.range(0);
  std::vector<double> S(static_cast<size_t>(n));
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> dist(80.0, 120.0);
  for (auto& s : S) s = dist(rng);

  for (auto _ : state) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      acc += bsm::price_all(S[static_cast<size_t>(i)], K, T, IV, 0.0, 0.0,
                            bsm::OptionType::Call)
                 .price;
    }
    benchmark::DoNotOptimize(acc);
  }
  state.SetItemsProcessed(state.iterations() * n);
}
BENCHMARK(BM_PriceAllBatch)->RangeMultiplier(8)->Range(1 << 10, 1 << 20);

}  // namespace
