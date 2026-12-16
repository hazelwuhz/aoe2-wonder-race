# Engine benchmark (issue #189)

Host: Intel(R) Xeon(R) Processor @ 2.30GHz, compiler 13.3.0, build optimized,NDEBUG.

Medians over repeats. Speed is game seconds per wall second for the game loop only (map loading excluded). Decision is all seats' controllers; step is Simulation::step.

## Headless

| case | seats | runs | end | game s/wall s (min-max) | step median / p95 ms | decision median / p95 ms | decision share | final pop | peak MiB | same digest |
|---|---|---|---|---|---|---|---|---|---|---|
| open | 2 | 3 | horizon | 617 (610-619) | 0.149 / 0.339 | 0.038 / 4.208 | 79% | 134 | 24 | yes |
| open | 4 | 3 | horizon | 265 (264-266) | 0.309 / 0.775 | 0.110 / 9.886 | 81% | 285 | 28 | yes |
| open | 8 | 3 | horizon | 123 (123-129) | 0.513 / 1.411 | 0.294 / 20.399 | 84% | 441 | 35 | yes |
| transport | 2 | 3 | horizon | 502 (483-506) | 0.103 / 0.284 | 0.042 / 4.817 | 87% | 111 | 24 | yes |
| transport | 4 | 3 | horizon | 390 (390-392) | 0.098 / 0.365 | 0.088 / 5.395 | 88% | 64 | 24 | yes |
| transport | 8 | 3 | horizon | 230 (226-234) | 0.141 / 0.658 | 0.106 / 8.653 | 88% | 104 | 25 | yes |
| walled | 2 | 3 | horizon | 361 (360-361) | 0.171 / 0.446 | 0.056 / 6.446 | 84% | 157 | 24 | yes |
| walled | 4 | 3 | horizon | 135 (129-141) | 0.344 / 0.947 | 0.155 / 17.982 | 88% | 325 | 35 | yes |
| walled | 8 | 3 | horizon | 48 (48-49) | 0.664 / 1.903 | 0.490 / 60.099 | 92% | 668 | 48 | yes |

### Where step time goes (share of Simulation::step, median run)

| case | seats | queues | grid | animals | villagers | units | tc_arrows | separation | construction | resources | fog | victory | largest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| open | 2 | 0% | 3% | 16% | 24% | 1% | 10% | 15% | 0% | 9% | 21% | 0% | villagers |
| open | 4 | 0% | 4% | 8% | 30% | 1% | 10% | 19% | 1% | 5% | 23% | 0% | villagers |
| open | 8 | 0% | 4% | 6% | 26% | 1% | 12% | 18% | 1% | 4% | 28% | 0% | fog |
| transport | 2 | 0% | 3% | 6% | 22% | 0% | 11% | 17% | 0% | 13% | 27% | 0% | fog |
| transport | 4 | 0% | 2% | 6% | 11% | 1% | 17% | 11% | 0% | 10% | 42% | 0% | fog |
| transport | 8 | 0% | 2% | 3% | 10% | 0% | 18% | 10% | 0% | 7% | 49% | 0% | fog |
| walled | 2 | 1% | 4% | 7% | 29% | 1% | 9% | 16% | 1% | 9% | 24% | 0% | villagers |
| walled | 4 | 1% | 4% | 4% | 29% | 1% | 9% | 19% | 1% | 6% | 26% | 0% | villagers |
| walled | 8 | 1% | 5% | 2% | 28% | 1% | 9% | 21% | 1% | 3% | 30% | 0% | fog |

### Engine counters per game second (median run, step only)

| case | seats | path_requests | path_region_rejects | path_expansions | path_cap_hits | nearby_queries | nearby_checks | separation_pairs | fog_sources | decision path_requests |
|---|---|---|---|---|---|---|---|---|---|---|
| open | 2 | 1.7 | 0.0 | 45.0 | 0.0 | 117.3 | 73.6 | 306.5 | 55.0 | 11.0 |
| open | 4 | 4.0 | 0.0 | 146.4 | 0.0 | 102.1 | 144.5 | 747.0 | 123.9 | 21.2 |
| open | 8 | 5.0 | 0.0 | 126.8 | 0.0 | 106.0 | 251.8 | 1230.9 | 200.7 | 49.2 |
| transport | 2 | 0.9 | 0.0 | 27.8 | 0.0 | 21.2 | 70.1 | 316.0 | 41.5 | 17.1 |
| transport | 4 | 0.4 | 0.0 | 3.8 | 0.0 | 24.1 | 43.6 | 248.8 | 33.6 | 13.0 |
| transport | 8 | 0.6 | 0.0 | 6.3 | 0.0 | 28.9 | 92.2 | 360.8 | 47.7 | 16.3 |
| walled | 2 | 2.0 | 0.0 | 51.6 | 0.0 | 26.3 | 74.2 | 476.0 | 202.4 | 15.5 |
| walled | 4 | 3.4 | 0.0 | 71.2 | 0.0 | 25.4 | 147.4 | 1323.2 | 398.9 | 52.7 |
| walled | 8 | 4.6 | 0.0 | 110.1 | 0.0 | 20.2 | 261.8 | 2873.7 | 792.8 | 131.8 |

## Live frames (the C ABI the viewers use)

| case | seats | runs | game s/wall s | step median / p95 ms | frame build+copy median / p95 ms | frame KiB mean / max | replay MiB raw / zlib |
|---|---|---|---|---|---|---|---|
| open | 2 | 3 | 170 | 0.292 / 4.418 | 0.141 / 0.185 | 110.5 / 117.9 | 517.9 / 62.52 |
| open | 4 | 3 | 109 | 0.591 / 10.591 | 0.216 / 0.318 | 146.1 / 159.7 | 685.0 / 77.39 |
| open | 8 | 3 | 69 | 1.099 / 20.232 | 0.345 / 0.477 | 211.2 / 234.2 | 990.1 / 97.12 |
| transport | 2 | 3 | 161 | 0.220 / 5.005 | 0.140 / 0.176 | 111.8 / 118.6 | 524.1 / 60.22 |
| transport | 4 | 3 | 136 | 0.304 / 5.743 | 0.183 / 0.258 | 138.9 / 141.8 | 651.0 / 62.05 |
| transport | 8 | 3 | 99 | 0.470 / 8.846 | 0.276 / 0.357 | 197.0 / 203.2 | 923.5 / 71.73 |
| walled | 2 | 3 | 120 | 0.393 / 7.273 | 0.216 / 0.342 | 151.7 / 160.9 | 710.9 / 79.00 |
| walled | 4 | 3 | 69 | 0.822 / 19.898 | 0.337 / 0.563 | 210.7 / 228.4 | 987.5 / 99.42 |
| walled | 8 | 3 | 33 | 1.615 / 60.219 | 0.612 / 0.778 | 328.7 / 359.7 | 1540.7 / 140.03 |

## Timing does not change the game

- open at 2 seats: ok
- open at 4 seats: ok
- open at 8 seats: ok
- walled at 2 seats: ok
- walled at 4 seats: ok
- walled at 8 seats: ok
- transport at 2 seats: ok
- transport at 4 seats: ok
- transport at 8 seats: ok
