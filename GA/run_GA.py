import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "Data Model"))
sys.path.insert(0, os.path.join(ROOT, "MA"))

import matplotlib.pyplot as plt
from GA_dataset import load_ga_dataset, \
    create_initial_population, \
    get_ga_resources, \
    get_valid_combinations, \
    get_suitable_rooms, \
    get_conflicting_pairs
from evaluator import TimetableEvaluator
from GA_experiments import run_all_experiments
from GA_visualization import plot_all_combinations

suitable_rooms = get_suitable_rooms(dataset)

def main():
    print("=== Running GA Experiments ===")
    dataset = load_ga_dataset()
    days, timeslots, room_ids = get_ga_resources(dataset)

    evaluator = TimetableEvaluator(
        valid_combinations=get_valid_combinations(dataset),
        course_sizes={str(c.id): int(c.num_students) for c in dataset.courses},
        room_capacities={str(r.id): int(r.capacity) for r in dataset.rooms},
        forbidden_slots=dataset.forbidden_slots,
        course_min_days={str(c.id): int(getattr(c, "min_distinct_days", 1)) for c in
            dataset.courses},
        conflicting_pairs=get_conflicting_pairs(dataset)
    )

    initial_population = create_initial_population(dataset, 50)

    # Run all 36 GA combinations
    results = run_all_experiments(
        evaluator=evaluator,
        initial_population=initial_population,
        days=days, timeslots=timeslots, room_ids=room_ids,
        generations=500,
        patience=60,
        seed=42,
        suitable_rooms=suitable_rooms,
    )

    plot_all_combinations(results)


if __name__ == "__main__":
    main()