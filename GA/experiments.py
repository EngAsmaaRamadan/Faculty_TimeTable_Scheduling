"""
Member 6 - Experiments: Baseline vs GA vs MA
============================================

Runs the two baselines (Random and Greedy), the GA and the MA on the same
dataset, several times each, and reports:

    * hard violations (clashes),
    * soft violations (gaps and bad course combinations),
    * fitness,
    * runtime in seconds.

It then saves:
    * experiments_results/summary.csv   - the table used in the report
    * experiments_results/convergence_<dataset>.png
    * experiments_results/comparison_<dataset>.png

Run it with:  python experiments.py
"""

import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
sys.path.append(str(ROOT_DIR / "Data Model"))
from dataset_io import load_json
from GA_dataset import (
    create_initial_population,
    get_ga_resources,
    get_valid_combinations,
)
from evaluator import TimetableEvaluator
from GA_engine import GeneticAlgorithm

try:
    from MA_engine import MemeticAlgorithm
    HAS_MA = True
except ImportError:
    HAS_MA = False

import baseline


def save_plot(path):
    import os as _os
    import time as _time
    tmp = path + ".tmp.png"
    last = None
    for _ in range(8):
        try:
            plt.gcf().savefig(tmp)
            _os.replace(tmp, path)
            return
        except OSError as exc:
            last = exc
            _time.sleep(0.8)
    raise last


RESULTS_DIR = "experiments_results"

METHODS = [ "GA", "MA"]

DATASETS = [
    str(ROOT_DIR / "Data Model" / "data" / "small.json"),
    str(ROOT_DIR / "Data Model" / "data" / "medium.json"),
    str(ROOT_DIR / "Data Model" / "data" / "large.json"),
    str(ROOT_DIR / "Data Model" / "data" / "comp01.json")
]
RUNS = 3
POPULATION_SIZE = 50
GENERATIONS = 200
LOCAL_SEARCH_STEPS = 10


def make_evaluator(dataset):
    return TimetableEvaluator(valid_combinations=get_valid_combinations(dataset))


def run_ga(dataset, evaluator, runs, seed=0):
    days, timeslots, room_ids = get_ga_resources(dataset)
    rows = []
    histories = []

    for run in range(runs):
        random.seed(seed + run)
        population = create_initial_population(dataset, POPULATION_SIZE)

        ga = GeneticAlgorithm(
            evaluator=evaluator,
            initial_population=population,
            days=days,
            timeslots=timeslots,
            room_ids=room_ids,
            selection_name="Tournament",
            crossover_name="Uniform",
            mutation_name="Random",
            generations=GENERATIONS,
        )

        start = time.time()
        result = ga.run()
        runtime = time.time() - start

        rows.append({
            "algorithm": "GA",
            "hard": result["hard_violations"],
            "soft": result["soft_violations"],
            "fitness": result["best_fitness"],
            "runtime": runtime,
        })
        histories.append(result["best_history"])

    return rows, histories


def run_ma(dataset, evaluator, runs, seed=0):
    days, timeslots, room_ids = get_ga_resources(dataset)
    rows = []
    histories = []

    for run in range(runs):
        random.seed(seed + run)
        population = create_initial_population(dataset, POPULATION_SIZE)

        ma = MemeticAlgorithm(
            evaluator=evaluator,
            initial_population=population,
            days=days,
            timeslots=timeslots,
            room_ids=room_ids,
            selection_name="Tournament",
            crossover_name="Uniform",
            mutation_name="Random",
            generations=GENERATIONS,
            local_search_steps=LOCAL_SEARCH_STEPS,
        )

        start = time.time()
        result = ma.run()
        runtime = time.time() - start

        rows.append({
            "algorithm": "MA",
            "hard": result["hard_violations"],
            "soft": result["soft_violations"],
            "fitness": result["best_fitness"],
            "runtime": runtime,
        })
        histories.append(result["best_history"])

    return rows, histories


def average(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def average_history(histories):
    longest = max(len(h) for h in histories)
    padded = [h + [h[-1]] * (longest - len(h)) for h in histories]
    return [
        sum(h[i] for h in padded) / len(padded)
        for i in range(longest)
    ]


def run_dataset(path, runs=RUNS):
    dataset = load_json(path)
    evaluator = make_evaluator(dataset)
    name = os.path.basename(path).replace(".json", "")

    random.seed(0)
    random_rows = baseline.run_random_baseline(dataset, evaluator, runs=runs)
    greedy_rows, _ = baseline.run_greedy_baseline(dataset, evaluator)
    ga_rows, ga_histories = run_ga(dataset, evaluator, runs)

    if HAS_MA:
        ma_rows, ma_histories = run_ma(dataset, evaluator, runs)
    else:
        ma_rows, ma_histories = [], []

    # the baselines do not report a runtime, so we time them again
    start = time.time()
    baseline.run_random_baseline(dataset, evaluator, runs=1)
    random_runtime = time.time() - start

    start = time.time()
    baseline.run_greedy_baseline(dataset, evaluator)
    greedy_runtime = time.time() - start

    for row in random_rows:
        row["runtime"] = random_runtime
    for row in greedy_rows:
        row["runtime"] = greedy_runtime

    all_rows = random_rows + greedy_rows + ga_rows + ma_rows
    present = [m for m in METHODS if any(r["algorithm"] == m for r in all_rows)]

    print("Dataset:", name, " lectures:", len(random_rows and baseline.build_events(dataset)))
    print("%-10s %8s %8s %12s %10s" % ("method", "hard", "soft", "fitness", "runtime"))

    for method in present:
        rows = [row for row in all_rows if row["algorithm"] == method]
        print("%-10s %8.2f %8.2f %12.6f %10.2f" % (
            method,
            average(rows, "hard"),
            average(rows, "soft"),
            average(rows, "fitness"),
            average(rows, "runtime"),
        ))

    # convergence plot: GA vs MA, best fitness per generation
    if ga_histories and ma_histories:
        plt.figure(figsize=(8, 5))
        plt.plot(average_history(ga_histories), label="GA")
        plt.plot(average_history(ma_histories), label="MA")
        plt.xlabel("Generation")
        plt.ylabel("Best fitness")
        plt.title("Convergence on " + name)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        save_plot(os.path.join(RESULTS_DIR, "convergence_" + name + ".png"))
        plt.close()

    # bar chart: hard and soft violations per method
    methods = present
    hard_values = [average([r for r in all_rows if r["algorithm"] == m], "hard") for m in methods]
    soft_values = [average([r for r in all_rows if r["algorithm"] == m], "soft") for m in methods]

    x = range(len(methods))
    plt.figure(figsize=(8, 5))
    plt.bar([i - 0.2 for i in x], hard_values, width=0.4, label="Hard violations")
    plt.bar([i + 0.2 for i in x], soft_values, width=0.4, label="Soft violations")
    plt.xticks(list(x), methods)
    plt.ylabel("Violations")
    plt.title("Comparison on " + name)
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()
    save_plot(os.path.join(RESULTS_DIR, "comparison_" + name + ".png"))
    plt.close()

    return name, all_rows


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = []

    for path in DATASETS:
        name, rows = run_dataset(path)
        for row in rows:
            row["dataset"] = name
        all_results.extend(rows)

    with open(os.path.join(RESULTS_DIR, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("dataset,algorithm,hard,soft,fitness,runtime\n")
        for row in all_results:
            f.write("%s,%s,%.4f,%.4f,%.6f,%.4f\n" % (
                row["dataset"], row["algorithm"], row["hard"], row["soft"],
                row["fitness"], row["runtime"],
            ))

    print()
    print("Saved to", RESULTS_DIR)
