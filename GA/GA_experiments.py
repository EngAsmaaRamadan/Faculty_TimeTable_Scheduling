import random, sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
sys.path.append(str(ROOT_DIR / "GA"))

from GA_engine import GeneticAlgorithm
from GA_operators import (
    SELECTION_METHODS,
    CROSSOVER_METHODS,
    MUTATION_METHODS
)
from GA_dataset import create_initial_population, POPULATION_SIZE

def run_all_experiments(
    dataset,
    evaluator,
    days, timeslots, room_ids,
    crossover_rate=0.85,
    generations=500,
    patience=60,
    seed=42,
    suitable_rooms=None,
):
    results = []
    total = len(SELECTION_METHODS) * len(CROSSOVER_METHODS) * len(MUTATION_METHODS)
    counter = 0

    for selection_name in SELECTION_METHODS:
        for crossover_name in CROSSOVER_METHODS:
            for mutation_name in MUTATION_METHODS:
                counter += 1
                print(f"\nExperiment {counter}/{total}")
                print(selection_name, "+", crossover_name, "+", mutation_name)

                random.seed(seed + counter)
                initial_population = create_initial_population(dataset, POPULATION_SIZE)

                algorithm = GeneticAlgorithm(
                    evaluator=evaluator,
                    initial_population=initial_population,
                    days=days, timeslots=timeslots, room_ids=room_ids,
                    selection_name=selection_name,
                    crossover_name=crossover_name,
                    mutation_name=mutation_name,
                    crossover_rate=crossover_rate,
                    generations=generations,
                    patience=patience,
                    suitable_rooms=suitable_rooms,
                )
                result = algorithm.run()
                result["experiment_id"] = counter
                results.append(result)

                print("Generations:", result["generations"])
                print("Runtime:", round(result["runtime"], 4))
                print("Fitness:", round(result["best_fitness"], 6))
                print("Hard:", result["hard_violations"], "Soft:", result["soft_violations"])

    return results