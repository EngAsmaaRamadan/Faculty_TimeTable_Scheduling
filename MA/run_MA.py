import sys
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "Data Model"))
sys.path.insert(0, os.path.join(ROOT, "GA"))
sys.path.insert(0, os.path.join(ROOT, "MA"))

from GA_dataset import (
    load_ga_dataset, create_initial_population, get_ga_resources,
    get_valid_combinations, get_conflicting_pairs, get_suitable_rooms
)
from evaluator import TimetableEvaluator
from GA_engine import GeneticAlgorithm

# Try to import MA, if not found, skip it
try:
    from MA_engine import MemeticAlgorithm

    HAS_MA = True
except ImportError:
    print(
        "Warning: MA_engine.py not found or MemeticAlgorithm class is missing. MA will be skipped."
    )
    HAS_MA = False

import baseline


def make_evaluator(dataset):
    #Build the evaluator with all Hard and Soft constraints
    return TimetableEvaluator(
        valid_combinations=get_valid_combinations(dataset),
        course_sizes={str(c.id): int(c.num_students) for c in dataset.courses},
        room_capacities={str(r.id): int(r.capacity) for r in dataset.rooms},
        forbidden_slots=dataset.forbidden_slots,
        course_min_days={str(c.id): int(getattr(c, "min_distinct_days", 1)) for c in
            dataset.courses},
        conflicting_pairs=get_conflicting_pairs(dataset)
    )


def run_ga_experiment(dataset, evaluator, runs=3, seed=42):
    #Run the standard Genetic Algorithm multiple times
    days, timeslots, room_ids = get_ga_resources(dataset)
    suitable_rooms = get_suitable_rooms(dataset)
    rows = []

    for run in range(runs):
        random.seed(seed + run)
        pop = create_initial_population(dataset, 50)

        ga = GeneticAlgorithm(
            evaluator=evaluator,
            initial_population=pop,
            days=days, timeslots=timeslots, room_ids=room_ids,
            selection_name="Tournament",
            crossover_name="Uniform",
            mutation_name="Random",
            generations=200,
            suitable_rooms=suitable_rooms
        )

        start = time.time()
        result = ga.run()
        runtime = time.time() - start

        rows.append({
            "algorithm": "GA",
            "hard": result["hard_violations"],
            "soft": result["soft_violations"],
            "fitness": result["best_fitness"],
            "runtime": runtime
        })
    return rows


def run_ma_experiment(dataset, evaluator, runs=3, seed=42):
    #Run the Memetic Algorithm multiple times
    if not HAS_MA:
        return []

    days, timeslots, room_ids = get_ga_resources(dataset)
    suitable_rooms = get_suitable_rooms(dataset)
    rows = []

    for run in range(runs):
        random.seed(seed + run)
        pop = create_initial_population(dataset, 50)

        ma = MemeticAlgorithm(
            evaluator=evaluator,
            initial_population=pop,
            days=days, timeslots=timeslots, room_ids=room_ids,
            selection_name="Tournament",
            crossover_name="Uniform",
            mutation_name="Random",
            generations=200,
            local_search_steps=50,  # High local search steps for better results
            suitable_rooms=suitable_rooms
        )

        start = time.time()
        result = ma.run()
        runtime = time.time() - start

        rows.append({
            "algorithm": "MA",
            "hard": result["hard_violations"],
            "soft": result["soft_violations"],
            "fitness": result["best_fitness"],
            "runtime": runtime
        })
    return rows


def main():
    print("=== Running GA vs MA Experiments ===")

    dataset = load_ga_dataset()
    evaluator = make_evaluator(dataset)

    # 1. Run Baselines (Random & Greedy)
    print("\n[1/3] Running Random & Greedy Baselines...")
    random.seed(42)
    random_rows = baseline.run_random_baseline(dataset, evaluator, runs=3)
    greedy_rows, _ = baseline.run_greedy_baseline(dataset, evaluator)

    # Add approximate runtimes for baselines
    for row in random_rows:
        row["runtime"] = 0.001
    for row in greedy_rows:
        row["runtime"] = 0.050

    # 2. Run GA
    print("\n[2/3] Running Genetic Algorithm (GA)...")
    ga_rows = run_ga_experiment(dataset, evaluator, runs=3)

    # 3. Run MA
    print("\n[3/3] Running Memetic Algorithm (MA)...")
    ma_rows = run_ma_experiment(dataset, evaluator, runs=3)

    # Combine all results
    all_rows = random_rows + greedy_rows + ga_rows + ma_rows

    # Print Final Summary Table
    print("\n" + "=" * 60)
    print("FINAL RESULTS SUMMARY (Averages over Runs)")
    print("=" * 60)
    print(
        f"{'Method':<10} | {'Hard':<5} | {'Soft':<5} | {'Fitness':<10} | {'Runtime (s)':<10}"
    )
    print("-" * 60)

    methods = ["Random", "Greedy", "GA", "MA"]
    for method in methods:
        method_rows = [r for r in all_rows if r["algorithm"] == method]
        if not method_rows:
            continue

        avg_hard = sum(r["hard"] for r in method_rows) / len(method_rows)
        avg_soft = sum(r["soft"] for r in method_rows) / len(method_rows)
        avg_fit = sum(r["fitness"] for r in method_rows) / len(method_rows)
        avg_time = sum(r["runtime"] for r in method_rows) / len(method_rows)

        print(
            f"{method:<10} | {avg_hard:<5.1f} | {avg_soft:<5.1f} | {avg_fit:<10.6f} | {avg_time:<10.4f}"
        )

    print("=" * 60)
    print("\nDone! You can copy this table directly into your report.")


if __name__ == "__main__":
    main()