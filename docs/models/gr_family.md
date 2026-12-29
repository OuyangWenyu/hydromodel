# GR Family (gr1a / gr2m / gr3j / gr5j / gr6j)

Besides GR4J, the project registers several other members of the GR model family:

| Model | Registered name | Parameters |
|-------|-----------------|------------|
| GR1A | `gr1a` | 1 |
| GR2M | `gr2m` | 2 |
| GR3J | `gr3j` | 3 |
| GR5J | `gr5j` | 5 |
| GR6J | `gr6j` | 6 |

All GR models follow the same NumPy/Numba function interface and are calibrated through the unified API.

## Daily routing and warmup

The fractions below apply to the water available for routing. Outlet
discharge also depends on the delay, storage and groundwater exchange.

| Model | Delay and partition | Routing storage |
|---|---|---|
| [GR3J](https://doi.org/10.1080/02626669909492221) | UH1 receives 90% and UH2 receives 10%. | X1 controls exchange. X2 is the capacity. |
| [GR4J](gr4j.md) | UH1 receives 90% and UH2 receives 10%. | UH1 feeds the routing store. |
| [GR5J](https://github.com/cran/airGR/blob/master/src/frun_GR5J.f90#L242-L254) | The airGR formulation delays the whole input through one symmetric UH2 before splitting 90% and 10%. | The 90% branch feeds the routing store. |
| [GR6J](https://github.com/cran/airGR/blob/master/src/frun_GR6J.f90#L254-L312) | UH1 receives 90% and UH2 receives 10%. | 60% of UH1 goes to the routing store and 40% to the exponential store. The latter retains a signed level. |

Each daily model runs the full record once. A warmup of N days excludes
the first N values from both output series. Runoff generated on those
days can still contribute to later discharge. The final store levels
alone cannot restart the pending unit hydrograph flows across separate
calls.

The corrections preserve this package's existing initial conditions.
Recalibrate parameters fitted with earlier versions before comparing
model skill. Keep the original software version with historical results.

## API Reference

::: hydromodel.models.gr2m
::: hydromodel.models.gr3j
::: hydromodel.models.gr5j
::: hydromodel.models.gr6j
