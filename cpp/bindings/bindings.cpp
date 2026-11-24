// pybind11 bindings for the BSM kernel.
//
// Two surfaces are exposed:
//   * scalar functions returning a PricingResult / float / Optional[float];
//   * *_batch functions taking equal-length 1-D float64 arrays and releasing
//     the GIL for the pure-C++ loop. NumPy broadcasting and reshaping are done
//     in the thin Python wrapper (backtester/__init__.py), so C++ only ever
//     sees contiguous equal-length arrays. The batch surface is an interface
//     contract (batched NumPy I/O, no per-event Python callbacks), not a
//     performance claim.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // std::optional <-> None

#include <limits>
#include <sstream>

#include "bsm/iv.hpp"
#include "bsm/pricing.hpp"

namespace py = pybind11;
using bsm::OptionType;
using bsm::PricingResult;

namespace {

using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::tuple price_all_batch(Arr S, Arr K, Arr t, Arr sigma, Arr r, Arr q,
                          OptionType type) {
    const auto bS = S.request(), bK = K.request(), bt = t.request();
    const auto bsig = sigma.request(), br = r.request(), bq = q.request();
    const py::ssize_t n = bS.size;

    Arr out_price(n), out_delta(n), out_gamma(n), out_vega(n), out_theta(n),
        out_rho(n);

    const double* pS = static_cast<double*>(bS.ptr);
    const double* pK = static_cast<double*>(bK.ptr);
    const double* pt = static_cast<double*>(bt.ptr);
    const double* psig = static_cast<double*>(bsig.ptr);
    const double* pr = static_cast<double*>(br.ptr);
    const double* pq = static_cast<double*>(bq.ptr);
    double* oP = static_cast<double*>(out_price.request().ptr);
    double* oD = static_cast<double*>(out_delta.request().ptr);
    double* oG = static_cast<double*>(out_gamma.request().ptr);
    double* oV = static_cast<double*>(out_vega.request().ptr);
    double* oT = static_cast<double*>(out_theta.request().ptr);
    double* oR = static_cast<double*>(out_rho.request().ptr);

    {
        py::gil_scoped_release release;  // re-acquired on scope exit / unwind
        for (py::ssize_t i = 0; i < n; ++i) {
            const PricingResult res =
                bsm::price_all(pS[i], pK[i], pt[i], psig[i], pr[i], pq[i], type);
            oP[i] = res.price;
            oD[i] = res.delta;
            oG[i] = res.gamma;
            oV[i] = res.vega;
            oT[i] = res.theta;
            oR[i] = res.rho;
        }
    }
    return py::make_tuple(out_price, out_delta, out_gamma, out_vega, out_theta,
                          out_rho);
}

Arr implied_volatility_batch(Arr target, Arr S, Arr K, Arr t, Arr r, Arr q,
                             OptionType type, double tol, int max_iter) {
    const auto bTgt = target.request();
    const py::ssize_t n = bTgt.size;
    Arr out(n);

    const double* pTgt = static_cast<double*>(bTgt.ptr);
    const double* pS = static_cast<double*>(S.request().ptr);
    const double* pK = static_cast<double*>(K.request().ptr);
    const double* pt = static_cast<double*>(t.request().ptr);
    const double* pr = static_cast<double*>(r.request().ptr);
    const double* pq = static_cast<double*>(q.request().ptr);
    double* oIV = static_cast<double*>(out.request().ptr);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto iv = bsm::implied_volatility(
                pTgt[i], pS[i], pK[i], pt[i], pr[i], pq[i], type, tol, max_iter);
            oIV[i] = iv ? *iv : nan;  // NaN where unattainable / non-convergent
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_bsm, m) {
    m.doc() = "Black-Scholes-Merton pricing kernel (C++ core).";

    py::enum_<OptionType>(m, "OptionType")
        .value("Call", OptionType::Call)
        .value("Put", OptionType::Put);

    py::class_<PricingResult>(m, "PricingResult")
        .def_readonly("price", &PricingResult::price)
        .def_readonly("delta", &PricingResult::delta)
        .def_readonly("gamma", &PricingResult::gamma)
        .def_readonly("vega", &PricingResult::vega)
        .def_readonly("theta", &PricingResult::theta)
        .def_readonly("rho", &PricingResult::rho)
        .def("__repr__", [](const PricingResult& r) {
            std::ostringstream os;
            os << "PricingResult(price=" << r.price << ", delta=" << r.delta
               << ", gamma=" << r.gamma << ", vega=" << r.vega
               << ", theta=" << r.theta << ", rho=" << r.rho << ")";
            return os.str();
        });

    m.def("price_all", &bsm::price_all, py::arg("S"), py::arg("K"),
          py::arg("t"), py::arg("sigma"), py::arg("r"), py::arg("q"),
          py::arg("option_type"),
          "Price + all Greeks (per share) sharing one d1/d2 computation.");
    m.def("price", &bsm::price, py::arg("S"), py::arg("K"), py::arg("t"),
          py::arg("sigma"), py::arg("r"), py::arg("q"), py::arg("option_type"));
    m.def("implied_volatility", &bsm::implied_volatility, py::arg("price"),
          py::arg("S"), py::arg("K"), py::arg("t"), py::arg("r"), py::arg("q"),
          py::arg("option_type"), py::arg("tol") = 1e-8,
          py::arg("max_iter") = 100,
          "Implied vol, or None if the price is outside no-arbitrage bounds.");

    m.def("theta_per_day", &bsm::theta_per_day,
          "Trader/screen theta per trading day (negative) from +dV/dt.");
    m.def("vega_per_point", &bsm::vega_per_point,
          "Vega per 1% vol move from per-unit-vol vega.");

    m.def("price_all_batch", &price_all_batch, py::arg("S"), py::arg("K"),
          py::arg("t"), py::arg("sigma"), py::arg("r"), py::arg("q"),
          py::arg("option_type"));
    m.def("implied_volatility_batch", &implied_volatility_batch,
          py::arg("price"), py::arg("S"), py::arg("K"), py::arg("t"),
          py::arg("r"), py::arg("q"), py::arg("option_type"),
          py::arg("tol") = 1e-8, py::arg("max_iter") = 100);
}
