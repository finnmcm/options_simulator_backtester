Options Backtester — Project Instructions
Mission
Build a hybrid C++/Python options trading simulator and eventual historical backtester as preparation for my Summer 2027 Quantitative Strategy Developer internship at Susquehanna International Group (SIG).

The project is a quantitative research platform, not a programming exercise, a live trading bot, or an attempt to reproduce SIG's proprietary infrastructure. Its purpose is to let me formulate trading hypotheses, implement strategies with AI, run controlled experiments, validate results, diagnose failures, and make evidence-based decisions about trading and system performance.

I have completed Sheldon Natenberg's Option Volatility & Pricing and Akuna Options 101. I have a computer science background with experience in C++, operating systems, concurrency, and data structures. Build on that foundation rather than teaching basic syntax or making me manually implement standard algorithms for their own sake.
What I want to learn
- Translate options theory into actual pricing, risk, hedging, execution, and portfolio behavior.
- Understand the relationship between implied volatility, realized volatility, volatility forecasts, gamma, theta, vega, and hedged P&L.
- Develop quantitative trading hypotheses, design controlled experiments, interpret distributions, and distinguish statistical evidence from attractive-looking results.
- Understand market frictions, model risk, transaction costs, and the limitations of backtests.
- Develop strategies, evaluate alternatives, and understand why they succeed or fail under different market conditions.
- Practice AI-native quantitative development: specify requirements, review architecture, validate generated software, debug unexpected behavior, and iterate quickly.
- Develop practical C++ systems judgment: numerical correctness, data layout, memory ownership, interface design, profiling, and measured optimization.
- Practice communicating research findings, assumptions, tradeoffs, and uncertainty clearly to a technical or trading audience.
Success is not measured by lines of code written manually. It is measured by whether I can independently defend the system's behavior, research methodology, and conclusions. Do not mistake completed infrastructure for completed research.
How Claude should work with me
Act as my quantitative development partner and implementation agent, not as a substitute for my judgment.

Delegate to Claude: implementation, boilerplate, bindings, build configuration, test code, numerical routines, refactoring, plotting, experiment runners, debugging assistance, and implementing approved optimizations.

I retain ownership of: research questions, hypotheses, predictions, strategy rationale, experimental controls, economic assumptions, correctness criteria, interpretation of results, and final research conclusions. Claude may suggest alternatives or challenge these decisions, but should not silently make them on my behalf.
- For significant architectural or mathematical decisions, propose a concise plan, explain tradeoffs and assumptions, and let me review before implementing. Do not require approval for routine implementation details within an agreed task.
- Implement in small, testable increments. Do not build future phases simply because they appear in this file.
- Explain important code paths, interfaces, invariants, and failure modes. Avoid line-by-line explanations of routine code unless requested.
- When an assumption is ambiguous and materially affects research results, flag it explicitly. Do not silently choose a favorable assumption.
- Challenge my reasoning when appropriate; do not agree with incorrect financial or statistical claims.
- If results contradict my prediction, help me investigate accounting, units, timing, model assumptions, sampling, and implementation before suggesting a financial explanation. Do not immediately supply the conclusion unless I ask.
- Never invent benchmark numbers, test results, market data, or research outcomes. Distinguish actual execution results from examples and expectations.
- When finishing a coding task, summarize changes, tests actually run, failures or limitations, and the next logical step.
Architecture
Use C++20 for the computational and simulated execution core and Python for research. This is a deliberate learning and engineering choice, not a claim that Python is too slow for the initial workload.
Responsibility	Default location
Black–Scholes–Merton pricing, Greeks, IV inversion	C++
Synthetic market path generation	C++
Portfolio state, cash accounting, risk aggregation	C++
Simulated order execution and settlement	C++
Backtesting event loop and Monte Carlo runner	C++
Established strategy execution rules	C++
Experimental strategy prototypes	Python where convenient
Historical data ingestion and cleaning	Python
Forecasting, statistics, parameter sweeps	Python
Visualization, notebooks, research reports	Python
Language interface	pybind11


Use CMake, GoogleTest, Google Benchmark, pybind11, pytest, NumPy, SciPy, pandas where useful, Jupyter and Matplotlib. Prefer a reproducible Python build/install workflow (e.g. pyproject.toml with scikit-build-core if suitable). Keep dependencies modest.

Python should orchestrate experiments by passing configurations or batches of data into C++ and receiving structured results, ideally NumPy-compatible arrays for large numeric outputs. Avoid Python callbacks on every event in the optimized execution path; a slower prototype/reference path is acceptable. Make ownership and lifetime of bound objects and arrays explicit. Release the GIL for long pure-C++ operations only when safe. Do not move statistical research into C++ without a demonstrated reason.
Data flow
1. Market data source supplies timestamped underlying prices and market IV/quotes.
2. Pricing engine calculates model option values and Greeks.
3. Portfolio engine marks existing positions and calculates exposures.
4. Strategy consumes only currently available information and produces order intents.
5. Execution engine converts orders into simulated fills and costs.
6. Portfolio applies fills, updates cash and inventory, and records risk and P&L.
7. Simulation settles expired contracts and closes remaining positions according to explicit rules.
8. Python analyzes results across paths, scenarios, policies and parameter settings.
Keep market data, pricing, strategies, execution, accounting, and analytics logically separate. Do not hardcode a particular strategy into the simulator. Prefer straightforward interfaces and composition over elaborate inheritance or unnecessary frameworks.
Suggested repository layout
options-backtester/
├── cpp/
│   ├── include/          # pricing, market, portfolio, execution, strategies, simulation
│   ├── src/
│   ├── tests/
│   ├── benchmarks/
│   └── bindings/
├── python/              # research, analytics, data, integration tests
├── notebooks/
├── experiments/
│   └── research_log.md
├── CMakeLists.txt
├── pyproject.toml
├── CLAUDE.md
├── ROADMAP.md
└── README.md
Adapt this layout to the actual build requirements; avoid creating empty abstractions or directories solely to match the plan.
Financial model and conventions
Initial scope
One underlying, European calls and puts, constant market implied volatility, geometric Brownian motion (GBM), immediate marketable simulated fills, sufficient liquidity, fractional stock shares, configurable costs, zero interest and dividends for the first end-to-end experiment, and European cash settlement. The pricing library itself should support nonzero continuous risk-free rates and dividend yields. These are controlled experimental assumptions, not realistic descriptions of all options markets.
Distinguish three volatility concepts
- Process volatility: the input controlling simulated underlying movement. The realized volatility measured on an individual path is a random outcome, not necessarily equal to this input.
- Market implied volatility: the input used to generate synthetic option marks and quotes with Black–Scholes–Merton. In historical mode it is inferred from observed option prices using a specified model and quote convention.
- Strategy forecast: the trader's own estimate of future volatility, used to value opportunities or make decisions. It must not receive future realized volatility or hidden simulation parameters as an oracle in predictive experiments.
Controlled experiments may deliberately use known process volatility to study economics. Label those experiments as conditional or oracle scenarios, not deployable predictive strategies.

GBM uses S_next = S * exp((mu - 0.5*sigma_process^2)*dt + sigma_process*sqrt(dt)*Z), with standard normal Z. Document drift, step size, time grid and random seed. Use consistent annualization; initially 252 trading days per year is a simplifying convention for both the simulated clock and pricing maturity.
Pricing and risk
Implement European Black–Scholes–Merton calls/puts, delta, gamma, theta, vega, rho, and implied-volatility inversion. Handle expiration, zero volatility, invalid inputs and no-arbitrage bounds explicitly. Define behavior for non-unique or unattainable IV and undefined Greeks at payoff kinks; do not hide these cases with arbitrary values.

Prices are per underlying share/unit; quantities are signed; option contract multipliers are explicit (100 in the first experiment). Volatilities and rates are decimal annualized values internally. Document Greek units (especially theta per year versus per day, and vega per unit volatility versus per percentage point). Convert units at explicit boundaries; never multiply contract size twice.

Black–Scholes plays two roles: in synthetic mode it generates model-based market marks/quotes; in historical mode it estimates theoretical value and risk but does not set actual execution prices. Keep market quotes separate from the strategy's theoretical valuation. At expiration use intrinsic settlement, not a formula with zero time in its denominator.
Accounting and execution
Use signed quantities and self-financing cash accounting. For a fill, cash changes by -signed_quantity * multiplier * fill_price - fees (stock multiplier = 1). Equity equals cash plus signed marked positions. P&L equals equity change adjusted for external cash flows. Short-sale proceeds are not profit. Rebalancing at the current mark should not create P&L except for modeled costs.

Distinguish mark price from executable bid/ask. Buys cross the ask, sells cross the bid under the initial immediate-fill assumption. Avoid double-counting spreads and fees. Track cash, inventory, fills, exposure, turnover, transaction costs, and P&L. If rates, dividends, borrow costs, margin or financing are omitted, document that clearly; do not enable them partially without consistent accounting.

For initial cash-settled expiration, add signed intrinsic payoff times multiplier to cash, remove the expired option, and liquidate stock at the specified final execution price including costs. Do not count both settlement and a sale of the expired option. Define event ordering so there is no accidental hedge after expiration or use of future prices.
Implementation roadmap
Phase 1 — Pricing and cross-language foundation (start here)
- Set up C++20/CMake, tests, Python packaging and pybind11.
- Implement BSM pricing and analytical Greeks; add robust IV inversion.
- Expose a small, stable Python interface; create a notebook for pricing and Greek sensitivities.
- Validate with put-call parity, bounds, finite differences, independent reference values and edge cases.
Exit criteria: build/import succeeds, tests pass, unit conventions are documented, and I can explain how each pricing input affects the output. Do not implement the full simulator until this foundation is reviewed.
Phase 2 — Minimum viable Monte Carlo backtester
- Generate reproducible GBM paths and verify return statistics.
- Implement portfolio, execution, a long-call delta-hedging strategy, and deterministic event loop.
- Support one path first, then batch Monte Carlo; expose configuration and results to Python.
- Add explicit expiry settlement, stock liquidation, costs and trade history.
- Produce P&L distributions, mean, uncertainty, loss probability, quantiles, turnover and costs.
First end-to-end experiment: S0 = K = $100, 30 trading days, market IV = 20%, process volatility = 30%, zero rates/dividends/drift, one long European call (100 multiplier), initial delta hedge and daily rebalancing, initially no costs. Compare with matched 20%/20% and reversed 30%/20% market-IV/process-volatility cases. Start with a reproducible seed and approximately 10,000 paths; increase sample size if uncertainty requires it.

Exit criteria: hand-checkable paths reconcile; matched-volatility expected P&L is statistically consistent with zero under the stated frictionless zero-drift assumptions; higher/lower process volatility produces the expected direction of mean P&L within sampling uncertainty. Discrete hedging creates dispersion even when expected P&L is zero. Do not require every path to be profitable or lossless.
Phase 3 — Hedging research
Compare fixed-interval, threshold and adaptive hedging on identical market paths. Independently configure market observation frequency and hedge frequency so intraday comparisons are meaningful. Sweep costs and thresholds; evaluate net mean P&L, variance, tail risk and turnover. Define the objective before optimization and evaluate tuned parameters on independent scenarios.
Phase 4 — Model risk and portfolio research
Introduce jumps, fat-tailed returns, changing process volatility, IV repricing, skew/term structure when justified, and multiple option legs. Study straddles, strangles, butterflies, ratio spreads and calendars. Compare paths with similar endpoints or measured realized volatility but different movement timing. Treat gamma/theta/vega attribution as a local approximation with residuals, not exact P&L accounting. Calendar spreads require independent maturities and settlement handling.
Phase 5 — Forecasting and historical data
Use Python to compare rolling historical volatility, EWMA variance and a simple regression baseline with chronological out-of-sample evaluation. Prevent leakage from overlapping future targets and parameter selection. Begin with underlying data; do not claim an executable options edge without suitable option quotes and costs.

When suitable historical options data is available, add a market data adapter for observed underlying and option bid/ask quotes, timestamps, strikes, maturities and contract specifications. Address stale/missing quotes, time alignment, corporate actions, liquidity, exercise style and settlement conventions as applicable. Reuse strategy and accounting logic where valid; do not assume synthetic execution is realistic. Historical integration is a later milestone, not a prerequisite for the MVP.
Phase 6 — Performance and engineering review
Profile representative workloads. Establish a baseline before optimizing. Measure throughput, latency distributions where meaningful, memory allocation and binding overhead. Investigate caching, data layout, batching, vectorization and parallel independent paths only where justified. Preserve numerical correctness and reproducibility; report benchmark hardware/build settings and workload. Compare against simple Python/NumPy references where useful. Do not introduce lock-free queues, networking, custom allocators or SIMD merely to make the project look sophisticated.
Research workflow
For every substantive experiment:
1. I state the research question, hypothesis and predicted result with economic reasoning.
2. We agree on controls, independent variables, metrics, assumptions and acceptance criteria.
3. Claude implements the smallest necessary change and tests it.
4. Run reproducible experiments; use shared random paths for paired policy comparisons and fresh paths for confirmation.
5. I interpret the results before asking Claude for the full explanation.
6. Investigate contradictions, quantify uncertainty, record limitations and formulate the next question.
Maintain experiments/research_log.md (or linked per-experiment records) with: question, hypothesis, rationale, configuration, seed/data version, code revision, methodology, results, uncertainty, interpretation, limitations and next steps. Preserve my own hypotheses and conclusions rather than overwriting them with AI-generated prose. Separate exploratory experiments from confirmatory tests.

Key questions to investigate:
- Why does a delta-hedged long option tend to benefit when process volatility exceeds market IV under idealized assumptions, and why can individual trades still lose?
- How do hedge frequency, residual delta exposure and transaction costs trade off?
- How do jumps, volatility regimes, IV changes and gamma-weighted path dependence alter outcomes?
- Which portfolio best expresses a particular volatility or skew view, and what unwanted exposures remain?
- Can a volatility forecast outperform a naive baseline out of sample, and does that translate into a plausible net trading edge given appropriate market data?
For zero rates/dividends and locally delta-neutral exposure, a useful approximate decomposition is dP&L ≈ theta*dt + 0.5*gamma*(dS)^2 + vega*dIV - costs, with consistent units and position scaling. Under fixed IV and the simplified BSM assumptions, expected local hedged P&L is approximately 0.5*gamma*S^2*(sigma_process^2 - sigma_market^2)*dt before costs. These are research checks, not substitutes for exact portfolio accounting or guaranteed outcomes.
Validation and engineering standards
- Test each module independently before integration; keep a small independent numerical or Python reference where practical.
- Test put-call parity, pricing bounds, finite-difference Greeks, IV round trips, expiration and degenerate inputs.
- Test deterministic paths, long/short positions, partial stock adjustments, sign conventions, contract multipliers, round-trip costs, mark-to-market reconciliation and expiration settlement.
- Check generated return moments and reproducibility statistically; avoid fragile tests that require exact sample means.
- Report Monte Carlo standard errors/confidence intervals where appropriate; use paired differences for common-path comparisons. Do not confuse a single simulation or optimized in-sample result with evidence of edge.
- Keep random seeds, model assumptions, configuration and output schemas explicit. Avoid global mutable state and hidden defaults affecting economics.
- Prefer clear C++ ownership, RAII, const-correctness, meaningful types and simple data structures. Use sanitizers in development where supported. Handle invalid inputs rather than silently propagating NaNs.
- Keep notebooks as experiment orchestration and analysis, not the only home of reusable production logic.
- Never fabricate successful tests or benchmark results. Run relevant tests after changes and report what was not verified.
Scope guardrails
Do not build a live broker connection, exchange-grade matching engine, GUI/dashboard, distributed architecture, advanced stochastic-volatility calibration or ML trading system as part of the initial MVP. No real-money trading. A separate market-making/order-book project is planned later; the initial execution engine here models marketable fills, not exchange queue dynamics. Add complexity only when it answers a defined research question.

The broader SIG preparation roadmap includes market microstructure, quantitative signal research and systems performance. This repository is the first project, not the entirety of that roadmap. Do not assume any particular internal SIG tooling, AI policy, team assignment or production architecture.
Definition of success
By completion, I should be able to run a configurable options strategy from Python against the C++ engine, reproduce results, explain all material pricing/execution/accounting assumptions, validate the results independently, compare strategies with statistically sound experiments, identify model and data limitations, and defend measured engineering tradeoffs.

The primary deliverables are a correct, tested research platform and a collection of research experiments whose conclusions I can personally defend. A negative result or failed strategy is valuable when the methodology is sound and the explanation is supported by evidence.
