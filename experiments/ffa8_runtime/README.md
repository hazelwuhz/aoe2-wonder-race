# Eight-player runtime through one hour

This is a runtime measurement on the archived eight-player simulator-generated maps. Each match could simulate up to 7,200 game seconds. Elapsed times below are computer time.

The first run returned 12 of 24 results under a ten-minute wall-clock limit. I kept those recorded times and replayed the 12 timeouts concurrently with a one-hour limit. Replays used the archived engine, map seeds, seat order, policy checkpoints and planner settings. This curve combines the original and replay timings. It does not control for differences in machine load between the two batches.

| Wall-clock cutoff | Results returned | Additional results from the replays |
|---|---:|---:|
| 10 min | 12/24 | 0 |
| 20 min | 12/24 | 0 |
| 30 min | 14/24 | 2 |
| 60 min | 22/24 | 10 |

The curve was flat from about 9 to 26 minutes. The last replay to return took 44.81 minutes. Matches 1 and 7 still had no result when the runner stopped them at one hour. Each had three online planners, including DESPOT. The timeout records lack final game state and resource diagnostics. They establish that the matches exceeded the wall-clock limit.

Archived executable SHA-256: `61465390f8a24a1a644a29894adeb3e268448fff300405c6ccd766a5e9e0fc73`.

[Per-match timings](match-timings.csv)

![Cumulative eight-player runtime curve](runtime-through-60-minutes.png)
