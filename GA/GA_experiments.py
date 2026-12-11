from GA_engine import GeneticAlgorithm

from GA_operators import (
    SELECTION_METHODS,
    CROSSOVER_METHODS,
    MUTATION_METHODS
)

from GA_dataset import (
    load_ga_dataset,
    create_initial_population,
    get_ga_resources,
    get_valid_combinations,
    POPULATION_SIZE
)

from evaluator import TimetableEvaluator

def run_all_experiments(
    evaluator,
    initial_population,
    days,
    timeslots,
    room_ids,
    crossover_rate=0.85
):

    results = []

    total = ( len(SELECTION_METHODS) * len(CROSSOVER_METHODS) * len(MUTATION_METHODS) )

    counter = 0

    for selection_name in SELECTION_METHODS:

        for crossover_name in CROSSOVER_METHODS:

            for mutation_name in MUTATION_METHODS:

                counter += 1

                print( f"\nExperiment {counter}/{total}" )

                print( selection_name, "+", crossover_name, "+", mutation_name )

                algorithm = GeneticAlgorithm(
                    evaluator=evaluator,
                    initial_population=initial_population,

                    days=days,
                    timeslots=timeslots,
                    room_ids=room_ids,

                    selection_name=selection_name,
                    crossover_name=crossover_name,
                    mutation_name=mutation_name,

                    crossover_rate=crossover_rate
                )

                result = algorithm.run()
                results.append(result)

                print( "Generations:", result["generations"] )

                print( "Runtime:", round(result["runtime"], 4) )

                print( "Fitness:", round(result["best_fitness"], 6) )

                print( "Hard Violations:", result["hard_violations"] )

                print( "Soft Violations:", result["soft_violations"] )

    return results

def get_best_results(results):

    best_quality = min(
        results,
        key=lambda r: (
            r["hard_violations"],
            r["soft_violations"],
            -r["best_fitness"]
        )
    )

    fastest = min( results, key=lambda r: r["runtime"] )

    fewest_generations = min( results, key=lambda r: r["generations"] )

    return {
        "best_quality": best_quality,
        "fastest": fastest,
        "fewest_generations": fewest_generations
    }

def print_all_results(results):

    print("\n ALL RESULTS ")

    print(
        f"{'Selection':<12}"
        f"{'Crossover':<13}"
        f"{'Mutation':<12}"
        f"{'Generations':<13}"
        f"{'Runtime':<12}"
        f"{'Fitness':<12}"
        f"{'Hard':<8}"
        f"{'Soft':<8}"
    )

    for result in results:

        print(
            f"{result['selection']:<12}"
            f"{result['crossover']:<13}"
            f"{result['mutation']:<12}"
            f"{result['generations']:<13}"
            f"{result['runtime']:<12.4f}"
            f"{result['best_fitness']:<12.6f}"
            f"{result['hard_violations']:<8}"
            f"{result['soft_violations']:<8}"
        )


def print_summary(results):

    best = get_best_results(results)

    best_quality = best["best_quality"]
    fastest = best["fastest"]
    fewest = best["fewest_generations"]

    print("\n BEST QUALITY ")

    print( best_quality["selection"],"+", best_quality["crossover"],"+", best_quality["mutation"] )

    print("Hard:", best_quality["hard_violations"])
    print("Soft:", best_quality["soft_violations"])
    print("Fitness:", best_quality["best_fitness"])

    print("\n FASTEST ")

    print( fastest["selection"],"+", fastest["crossover"],"+", fastest["mutation"] )

    print("Runtime:", fastest["runtime"])

    print("\n FEWEST GENERATIONS ")

    print( fewest["selection"],"+", fewest["crossover"],"+", fewest["mutation"] )

    print("Generations:", fewest["generations"])

def run_dataset_experiments(crossover_rate=0.85):

    dataset = load_ga_dataset()

    initial_population = create_initial_population( dataset, POPULATION_SIZE )

    days, timeslots, room_ids = get_ga_resources(dataset)

    valid_combinations = get_valid_combinations(dataset)

    evaluator = TimetableEvaluator( valid_combinations=valid_combinations )

    results = run_all_experiments(
        evaluator=evaluator,
        initial_population=initial_population,
        days=days,
        timeslots=timeslots,
        room_ids=room_ids,
        crossover_rate=crossover_rate
    )

    print_all_results(results)
    print_summary(results)

    return results
