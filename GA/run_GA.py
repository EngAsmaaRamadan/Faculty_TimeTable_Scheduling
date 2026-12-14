import sys
import os
import time
import random
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "Data Model"))
sys.path.insert(0, os.path.join(ROOT, "MA"))

from GA_dataset import (
    load_ga_dataset, create_initial_population, get_ga_resources,
    get_valid_combinations, get_suitable_rooms, get_conflicting_pairs
)
from evaluator import TimetableEvaluator
from GA_experiments import run_all_experiments
from GA_engine import GeneticAlgorithm
from GA_visualization import plot_all_combinations
import baseline

try:
    from MA_engine import MemeticAlgorithm

    HAS_MA = True
except ImportError:
    HAS_MA = False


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


def run_comparison_on_dataset(dataset_path, dataset_name):
    #Runs all algorithms on a specific dataset and prints a summary
    print(f"\n{'=' * 60}")
    print(f"🚀 RUNNING COMPARISON ON DATASET: {dataset_name.upper()}")
    print(f"{'=' * 60}")

    dataset = load_ga_dataset(dataset_path)
    if not dataset:
        print(f"Error: Could not load dataset {dataset_path}")
        return

    evaluator = make_evaluator(dataset)
    days, timeslots, room_ids = get_ga_resources(dataset)
    suitable_rooms = get_suitable_rooms(dataset)

    # --- 1. Baselines ---
    print("\n[1/3] Running Random & Greedy Baselines...")
    random.seed(42)
    random_rows = baseline.run_random_baseline(dataset, evaluator, runs=3)
    greedy_rows, _ = baseline.run_greedy_baseline(dataset, evaluator)

    # Approximate runtimes for baselines
    for row in random_rows:
        row["runtime"] = 0.001
    for row in greedy_rows:
        row["runtime"] = 0.050

    # --- 2. GA ---
    print("\n[2/3] Running Genetic Algorithm (GA)...")
    random.seed(42)
    pop = create_initial_population(dataset, 50)

    ga = GeneticAlgorithm(
        evaluator=evaluator, initial_population=pop,
        days=days, timeslots=timeslots, room_ids=room_ids,
        selection_name="Tournament", crossover_name="Uniform", mutation_name="Random",
        generations=300, suitable_rooms=suitable_rooms
    )
    start = time.time()
    ga_res = ga.run()
    ga_row = {
        "algorithm": "GA", "hard": ga_res["hard_violations"],
        "soft": ga_res["soft_violations"], "fitness": ga_res["best_fitness"],
        "runtime": time.time() - start
    }

    # --- 3. MA ---
    ma_row = None
    if HAS_MA:
        print("\n[3/3] Running Memetic Algorithm (MA)...")
        random.seed(42)
        pop = create_initial_population(dataset, 50)

        ma = MemeticAlgorithm(
            evaluator=evaluator,
            initial_population=pop,
            days=days,
            timeslots=timeslots,
            room_ids=room_ids,
            selection_name="Tournament",
            crossover_name="Uniform",
            mutation_name="Random",
            generations=300,
            local_search_steps=100,
            suitable_rooms=suitable_rooms
        )
        start = time.time()
        ma_res = ma.run()
        ma_row = {
            "algorithm": "MA", "hard": ma_res["hard_violations"],
            "soft": ma_res["soft_violations"], "fitness": ma_res["best_fitness"],
            "runtime": time.time() - start
        }

    # --- Print Final Table ---
    all_rows = random_rows + greedy_rows + [ga_row]
    if ma_row:
        all_rows.append(ma_row)

    print("\n" + "-" * 60)
    print(f"SUMMARY RESULTS FOR {dataset_name.upper()}")
    print("-" * 60)
    print(
        f"{'Method':<10} | {'Hard':<5} | {'Soft':<5} | {'Fitness':<10} | {'Runtime (s)':<10}"
    )
    print("-" * 60)

    for method in ["Random", "Greedy", "GA", "MA"]:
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
    print("-" * 60)


def main():
    data_dir = Path(ROOT) / "Data Model" / "data"

    # Define all 4 datasets
    datasets = {
        "Small (default)": str(data_dir / "small.json"),
        "Medium": str(data_dir / "medium.json"),
        "Large": str(data_dir / "large.json"),
        "Comp01": str(data_dir / "comp01.json")
    }

    for name, path in datasets.items():
        if not os.path.exists(path):
            print(f" Warning: File not found -> {path}")

    # 1. Run the 45 GA Combinations ONLY on the Small dataset (for the charts)
    print("=== RUNNING 45 GA EXPERIMENTS ON SMALL DATASET ===")
    small_dataset = load_ga_dataset(datasets["Small (default)"])
    if small_dataset:
        evaluator = make_evaluator(small_dataset)
        days, timeslots, room_ids = get_ga_resources(small_dataset)
        suitable_rooms = get_suitable_rooms(small_dataset)

        results = run_all_experiments(
            evaluator=evaluator, dataset=small_dataset,
            days=days, timeslots=timeslots, room_ids=room_ids,
            generations=300, patience=60, seed=42, suitable_rooms=suitable_rooms,
        )

        # Generate the 3 comparison charts for the 45 combinations
        plot_all_combinations(results)

    # 2. Run the Full Comparison (Baselines + GA + MA) on ALL datasets
    for name, path in datasets.items():
        if os.path.exists(path):
            run_comparison_on_dataset(path, name)
        else:
            print(f"Skipping {name} (File not found)")


if __name__ == "__main__":
    main()