# Benchmarks

Measurement-only performance baseline (no optimization). Two tiers: a Python
end-to-end harness and a C++ kernel micro-suite. See PHASE_2 / the project
roadmap for scope.

## Python harness (end-to-end + component breakdown)

```bash
python -m backtester.bench               # full run, prints a summary
python -m backtester.bench --quick       # smaller scaling sweep
python -m backtester.bench --out benchmarks/results/run.json
```

Measures: component breakdown (path-gen / C++ pricing / accounting / stats),
C++ kernel vs a vectorized NumPy/SciPy reference, pybind binding overhead,
throughput scaling with N, and grid memory footprint. Each result carries
environment provenance (CPU, versions, git sha).

`benchmarks/baseline.json` is a committed reference snapshot; raw runs under
`benchmarks/results/` are gitignored.

## C++ kernel micro-suite (Google Benchmark)

Pure-C++ kernel cost, isolated from the Python boundary. Opt-in (fetches Google
Benchmark). **Build Release** — Debug numbers are meaningless.

```bash
cmake -S . -B build-bench -DBSM_BUILD_BENCHMARKS=ON -DBSM_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --target bsm_bench -j4
./build-bench/cpp/benchmarks/bsm_bench --benchmark_min_time=0.2s
# JSON out: --benchmark_format=json --benchmark_out=benchmarks/results/cpp.json
```

Benchmarks: scalar `price` / `price_all`, one `implied_volatility` inversion,
and a pure-C++ batch throughput sweep (directly comparable to the pybind/NumPy
pricings/s from the Python harness — the comparison localizes whether time is
spent in math or at the Python boundary).
