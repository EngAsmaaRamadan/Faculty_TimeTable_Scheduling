"""
Member 4 - MA Experiments: tuning the number of local search steps
===================================================================

Runs the MA several times with different numbers of local search steps
(0 steps = plain GA) and compares:
    - hard / soft violations of the best timetable
    - best fitness and total penalty
    - runtime and number of generations
    - how many runs reached a clash-free timetable (hard = 0)

Fairness rules:
    - In run k, every steps setting starts from the SAME initial population.
    - All settings use the same GA operators, fitness function and stopping
      rules. Only local_search_steps changes.

Results are saved in the folder MA_results/ (CSV table + charts).
"""

import csv
import os
import random
import statistics

from GA_dataset import (
    load_ga_dataset,
    create_initial_population,
    get_ga_resources,
    get_valid_combinations,
    POPULATION_SIZE
)

from evaluator import TimetableEvaluator
from MA_engine import MemeticAlgorithm
from MA_visualization import plot_steps_comparison, plot_steps_convergence


RESULTS_DIR = "MA_results"


def run_local_search_tuning(
    steps_list=(0, 5, 10, 20, 40),
    runs=3,
    selection_name="Tournament",
    crossover_name="Uniform",
    mutation_name="Random",
    crossover_rate=0.85,
    local_search_rate=0.5,
    neighbours_per_step=8,
    generations=200,
    patience=40,
    seed=42
):

    random.seed(seed)

    dataset = load_ga_dataset()
    days, timeslots, room_ids = get_ga_resources(dataset)
    evaluator = TimetableEvaluator(
        valid_combinations=get_valid_combinations(dataset)
    )

    print("Dataset:", dataset.name)
    print("Operators:", selection_name, "+", crossover_name, "+", mutation_name)
    print("Steps settings:", list(steps_list), "| runs per setting:", runs)

    # One initial population per run, shared by all steps settings
    initial_populations = [
        create_initial_population(dataset, POPULATION_SIZE)
        for _ in range(runs)
    ]

    all_results = {steps: [] for steps in steps_list}

    for run_index in range(runs):
        for steps in steps_list:

            random.seed(seed + run_index)

            algorithm = MemeticAlgorithm(
                evaluator=evaluator,
                initial_population=initial_populations[run_index],
                days=days,
                timeslots=timeslots,
                room_ids=room_ids,
                selection_name=selection_name,
                crossover_name=crossover_name,
                mutation_name=mutation_name,
                crossover_rate=crossover_rate,
                generations=generations,
                patience=patience,
                local_search_steps=steps,
                local_search_rate=local_search_rate,
                neighbours_per_step=neighbours_per_step
            )

            result = algorithm.run()
            all_results[steps].append(result)

            print(
                f"run {run_index + 1}/{runs} | steps={steps:<3} | "
                f"hard={result['hard_violations']:<3} "
                f"soft={result['soft_violations']:<4} "
                f"gens={result['generations']:<4} "
                f"time={result['runtime']:.2f}s"
            )

    summary = summarise(all_results)
    print_summary_table(summary)
    save_summary_csv(summary, dataset.name)

    plot_steps_comparison(summary, RESULTS_DIR, name=dataset.name)
    plot_steps_convergence(all_results, RESULTS_DIR, name=dataset.name)

    return all_results, summary


def summarise(all_results):
    summary = []

    for steps, results in all_results.items():

        def avg(key):
            return statistics.mean(r[key] for r in results)

        summary.append({
            "steps": steps,
            "runs": len(results),
            "avg_hard": avg("hard_violations"),
            "avg_soft": avg("soft_violations"),
            "avg_penalty": avg("total_penalty"),
            "best_penalty": min(r["total_penalty"] for r in results),
            "avg_fitness": avg("best_fitness"),
            "avg_runtime": avg("runtime"),
            "avg_ls_time": avg("local_search_time"),
            "avg_generations": avg("generations"),
            "avg_best_found_generation": avg("best_found_generation"),
            "clash_free_runs": sum(1 for r in results if r["hard_violations"] == 0),
        })

    return summary


def print_summary_table(summary):

    print("\n LOCAL SEARCH STEPS TUNING (averages over runs) ")

    print(
        f"{'Steps':<7}{'Hard':<8}{'Soft':<9}{'Penalty':<10}"
        f"{'Runtime':<10}{'Gens':<8}{'Clash-free':<10}"
    )

    for row in summary:
        print(
            f"{row['steps']:<7}"
            f"{row['avg_hard']:<8.2f}"
            f"{row['avg_soft']:<9.2f}"
            f"{row['avg_penalty']:<10.1f}"
            f"{row['avg_runtime']:<10.2f}"
            f"{row['avg_generations']:<8.1f}"
            f"{row['clash_free_runs']}/{row['runs']}"
        )

    best = min(summary, key=lambda r: (r["avg_hard"], r["avg_soft"], r["avg_runtime"]))
    print("\nBest setting: local_search_steps =", best["steps"])


def save_summary_csv(summary, dataset_name):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    path = os.path.join(RESULTS_DIR, f"ls_steps_tuning_{dataset_name}.csv")

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("Saved:", path)
