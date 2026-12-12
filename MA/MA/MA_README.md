# Member 4 — Memetic Algorithm (MA)

Project 23: Faculty Timetable Scheduling (AI310 / CS361).

The MA is the team's GA plus a local search phase. Every generation:
selection → crossover → mutation (from `GA_engine.py`) → **local search on the
new children** (this part) → evaluation, elitism and stopping (from `GA_engine.py`).

## Files

| File | What it does |
|---|---|
| `MA_engine.py` | `MemeticAlgorithm` class. Inherits `GeneticAlgorithm` and adds local search after mutation. |
| `MA_local_search.py` | Conflict-directed hill climbing (the local search). |
| `MA_delta.py` | Delta (incremental) evaluation so local search is fast. Counts the same violations as `evaluator.py`. |
| `MA_experiments.py` | Tuning experiment: number of local search steps (0 = GA only). |
| `MA_visualization.py` | Charts for the experiment (saved as PNG). |
| `run_MA.py` | Runs the experiment. |
| `test_MA.py` | Tests (delta = evaluator, never worse, repairs clashes, MA runs). |
| `MA_flowchart.pdf` / `.png` | Flowchart of the MA. |
| `MA_results/` | CSV + charts from the runs on `medium.json` and `comp01.json`. |

## How to run

Put these files in the same folder as the GA and data model files
(`GA_engine.py`, `GA_operators.py`, `GA_dataset.py`, `data_model.py`, `loader.py`,
`dataset_io.py`, `data/`) and member 2's fitness code saved as **`evaluator.py`**.

```
python test_MA.py
python run_MA.py
```

Choose the dataset with `DATASET_FILE` in `GA_dataset.py`.

## MA parameters

| Parameter | Default | Meaning |
|---|---|---|
| `local_search_steps` | 10 | Hill-climbing steps per child (0 = plain GA) |
| `local_search_rate` | 0.5 | Probability that a child gets local search |
| `neighbours_per_step` | 8 | Moves tried in each step |
| `use_delta_evaluation` | True | False = score every move with `evaluator.py` (slower) |

All GA parameters (operators, crossover rate, mutation rate, generations, patience)
are the same as in `GA_engine.py`.

## Example

```python
from MA_engine import MemeticAlgorithm

ma = MemeticAlgorithm(evaluator, initial_population, days, timeslots, room_ids,
                      "Tournament", "Uniform", "Random",
                      local_search_steps=10)
result = ma.run()   # same result dict as the GA + local search stats
```

## Results (Tournament + Uniform + Random, 200 generations, local_search_rate 0.5)

comp01.json (real ITC-2007 data, 160 lectures), average of 2 runs:

| Steps | Hard | Soft | Runtime (s) | Clash-free runs |
|---|---|---|---|---|
| 0 (GA) | 20.5 | 398.0 | 2.8 | 0/2 |
| 5 | 1.0 | 362.0 | 13.4 | 1/2 |
| 10 | 0.0 | 326.0 | 22.4 | 2/2 |
| 20 | 0.0 | 293.5 | 30.8 | 2/2 |
| 40 | 0.0 | 282.0 | 61.5 | 2/2 |

medium.json (84 lectures), average of 3 runs:

| Steps | Hard | Soft | Runtime (s) | Clash-free runs |
|---|---|---|---|---|
| 0 (GA) | 0.0 | 73.0 | 1.6 | 3/3 |
| 5 | 0.0 | 45.7 | 9.5 | 3/3 |
| 10 | 0.0 | 41.3 | 13.5 | 3/3 |
| 20 | 0.0 | 41.7 | 21.4 | 3/3 |
| 40 | 0.0 | 38.7 | 29.4 | 3/3 |

Runtimes depend on the machine.
