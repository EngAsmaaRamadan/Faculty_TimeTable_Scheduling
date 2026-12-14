import sys
import os
import time
import random
from pathlib import Path

# 1. Fix Paths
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

try:
    from MA_engine import MemeticAlgorithm

    HAS_MA = True
except ImportError:
    HAS_MA = False


def make_evaluator(dataset):
    """Build the evaluator with all Hard and Soft constraints."""
    return TimetableEvaluator(
        valid_combinations=get_valid_combinations(dataset),
        course_sizes={str(c.id): int(c.num_students) for c in dataset.courses},
        room_capacities={str(r.id): int(r.capacity) for r in dataset.rooms},
        forbidden_slots=dataset.forbidden_slots,
        course_min_days={str(c.id): int(getattr(c, "min_distinct_days", 1)) for c in
            dataset.courses},
        conflicting_pairs=get_conflicting_pairs(dataset)
    )


def print_best_combinations(results):
    """Finds and prints the best combination for Fitness, Runtime, and Generations."""
    print("\n" + "=" * 65)
    print("🏆 BEST COMBINATIONS OUT OF 36 EXPERIMENTS 🏆")
    print("=" * 65)

    # 1. Best Fitness (Highest Fitness)
    best_fitness_res = max(
        results,
        key=lambda r: (r["best_fitness"], -r["hard_violations"], -r["soft_violations"])
    )
    print("\n⭐ BEST FITNESS (Highest Fitness Score):")
    print(
        f"   Combination : {best_fitness_res['selection']} + {best_fitness_res['crossover']} + {best_fitness_res['mutation']}"
    )
    print(f"   Fitness     : {best_fitness_res['best_fitness']:.6f}")
    print(
        f"   Hard/Soft   : {best_fitness_res['hard_violations']} / {best_fitness_res['soft_violations']}"
    )
    print(f"   Generations : {best_fitness_res['generations']}")
    print(f"   Runtime     : {best_fitness_res['runtime']:.4f} s")

    # 2. Fastest Runtime (Lowest Runtime)
    fastest_res = min(results, key=lambda r: r["runtime"])
    print("\n FASTEST RUNTIME (Lowest Time):")
    print(
        f"   Combination : {fastest_res['selection']} + {fastest_res['crossover']} + {fastest_res['mutation']}"
    )
    print(f"   Runtime     : {fastest_res['runtime']:.4f} s")
    print(f"   Fitness     : {fastest_res['best_fitness']:.6f}")
    print(
        f"   Hard/Soft   : {fastest_res['hard_violations']} / {fastest_res['soft_violations']}"
    )
    print(f"   Generations : {fastest_res['generations']}")

    # 3. Fewest Generations (Lowest Generations)
    fewest_gen_res = min(results, key=lambda r: r["generations"])
    print("\n FEWEST GENERATIONS (Fastest Convergence):")
    print(
        f"   Combination : {fewest_gen_res['selection']} + {fewest_gen_res['crossover']} + {fewest_gen_res['mutation']}"
    )
    print(f"   Generations : {fewest_gen_res['generations']}")
    print(f"   Fitness     : {fewest_gen_res['best_fitness']:.6f}")
    print(
        f"   Hard/Soft   : {fewest_gen_res['hard_violations']} / {fewest_gen_res['soft_violations']}"
    )
    print(f"   Runtime     : {fewest_gen_res['runtime']:.4f} s")

    print("=" * 65 + "\n")


def run_comparison_on_dataset(dataset_path, dataset_name):
    """Runs GA and MA only, and prints a summary."""
    print(f"\n{'=' * 60}")
    print(f" RUNNING COMPARISON ON DATASET: {dataset_name.upper()}")
    print(f"{'=' * 60}")

    dataset = load_ga_dataset(dataset_path)
    if not dataset:
        print(f"Error: Could not load dataset {dataset_path}")
        return

    evaluator = make_evaluator(dataset)
    days, timeslots, room_ids = get_ga_resources(dataset)
    suitable_rooms = get_suitable_rooms(dataset)

    # --- 1. GA ---
    print("\n[1/2] Running Genetic Algorithm (GA)...")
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

    # --- 2. MA ---
    ma_row = None
    if HAS_MA:
        print("\n[2/2] Running Memetic Algorithm (MA)...")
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

    # --- Print Summary Table (GA vs MA) ---
    all_rows = [ga_row]
    if ma_row:
        all_rows.append(ma_row)

    print("\n" + "-" * 60)
    print(f"SUMMARY RESULTS FOR {dataset_name.upper()} (GA vs MA)")
    print("-" * 60)
    print(
        f"{'Method':<10} | {'Hard':<5} | {'Soft':<5} | {'Fitness':<10} | {'Runtime (s)':<10}"
    )
    print("-" * 60)

    for method in ["GA", "MA"]:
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
    datasets = {
        "Small (default)": str(data_dir / "small.json"),
        "Large": str(data_dir / "large.json"),
        "Comp01": str(data_dir / "comp01.json")
    }

    # 1. Run 36 GA Combinations on Small Dataset
    print("=== RUNNING 36 GA EXPERIMENTS ON SMALL DATASET ===")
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

        #  Call the function to print the best combinations HERE
        print_best_combinations(results)

        # Plot the visualizations
        plot_all_combinations(results)

    # 2. Run GA vs MA Comparison on all datasets
    for name, path in datasets.items():
        if os.path.exists(path):
            run_comparison_on_dataset(path, name)


if __name__ == "__main__":
    main()