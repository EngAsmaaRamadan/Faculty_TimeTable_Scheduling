import random
import time
from copy import deepcopy

from GA_operators import (
    roulette_selection,
    tournament_selection,
    rank_selection,
    one_point_crossover,
    two_point_crossover,
    uniform_crossover,
    random_mutation,
    time_mutation,
    room_mutation,
    swap_mutation,
    guided_mutation
)

class GeneticAlgorithm:

    def __init__(
        self,
        evaluator,
        initial_population,
        days,
        timeslots,
        room_ids,
        selection_name,
        crossover_name,
        mutation_name,
        crossover_rate=0.85,
        generations=200,
        mutation_rate=0.05,
        patience=40,
        suitable_rooms=None
    ):
        self.evaluator = evaluator
        self.population = initial_population

        self.days = days
        self.timeslots = timeslots
        self.room_ids = room_ids

        self.selection_name = selection_name
        self.crossover_name = crossover_name
        self.mutation_name = mutation_name

        self.crossover_rate = crossover_rate
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.patience = patience
        self.suitable_rooms = suitable_rooms

        self.selection_methods = {
            "Roulette": roulette_selection,
            "Tournament": tournament_selection,
            "Rank": rank_selection
        }

        self.crossover_methods = {
            "One Point": one_point_crossover,
            "Two Point": two_point_crossover,
            "Uniform": uniform_crossover
        }

        self.mutation_methods = {
            "Random": random_mutation,
            "Time Only": time_mutation,
            "Room Only": room_mutation,
            "Swap": swap_mutation,
            "Guided": guided_mutation
        }


    def evaluate_population(self):
        results = []

        for chromosome in self.population:

            fitness, details = self.evaluator.calculate_fitness( chromosome )

            results.append({
                "fitness": fitness,
                "hard": details["hard_violations"],
                "soft": details["soft_violations"],
                "penalty": details["total_penalty"]
            })

        return results

    def sort_population(self, results):
        combined = list(zip(self.population, results))

        combined.sort(
            key=lambda item: (
                item[1]["hard"],
                item[1]["soft"],
                -item[1]["fitness"]
            )
        )

        self.population = [ item[0] for item in combined ]

        sorted_results = [ item[1] for item in combined ]

        return sorted_results

    def calculate_diversity(self):
        if not self.population:
            return 0

        unique_solutions = set()

        for chromosome in self.population:

            solution = tuple(
                ( gene.room_id, gene.day, gene.timeslot )
                for gene in chromosome
            )

            unique_solutions.add(solution)

        return len(unique_solutions) / len(self.population)

    def create_new_population(self, results):

        fitness_scores = [ result["fitness"] for result in results ]

        selection = self.selection_methods[ self.selection_name ]

        crossover = self.crossover_methods[ self.crossover_name ]

        mutation = self.mutation_methods[ self.mutation_name ]

        population_size = len(self.population)

        elite_count = max(2, population_size // 10)
        new_population = [deepcopy(self.population[i]) for i in range(elite_count)]

        if population_size > 1:
            new_population.append( deepcopy(self.population[1]) )

        parents = selection( self.population, fitness_scores, population_size )

        while len(new_population) < population_size:

            parent1 = random.choice(parents)
            parent2 = random.choice(parents)

            if random.random() < self.crossover_rate:
                child1, child2 = crossover( parent1, parent2 )
            else:
                child1 = parent1[:]
                child2 = parent2[:]

            child1 = mutation(
                child1,
                self.days,
                self.timeslots,
                self.room_ids,
                self.mutation_rate,
                self.suitable_rooms,
                evaluator=self.evaluator
            )

            child2 = mutation(
                child2,
                self.days,
                self.timeslots,
                self.room_ids,
                self.mutation_rate,
                self.suitable_rooms,
                evaluator=self.evaluator
            )

            new_population.append(child1)

            if len(new_population) < population_size:
                new_population.append(child2)

        self.population = new_population

    def run(self):

        start_time = time.time()

        best_solution = None
        best_result = None
        best_found_generation = 0

        best_history = []
        average_history = []

        no_improvement = 0
        actual_generations = 0

        for generation in range(self.generations):

            results = self.evaluate_population()
            results = self.sort_population(results)

            current_best = results[0]

            average_fitness = sum( result["fitness"] for result in results ) / len(results)

            best_history.append(current_best["fitness"])
            average_history.append(average_fitness)

            actual_generations = generation + 1

            current_quality = (
                current_best["hard"],
                current_best["soft"],
                -current_best["fitness"]
            )

            if best_result is None:

                best_solution = deepcopy(self.population[0])
                best_result = current_best.copy()
                best_found_generation = generation + 1
                no_improvement = 0

            else:

                previous_quality = (
                    best_result["hard"],
                    best_result["soft"],
                    -best_result["fitness"]
                )

                if current_quality < previous_quality:

                    best_solution = deepcopy(self.population[0])
                    best_result = current_best.copy()
                    best_found_generation = generation + 1
                    no_improvement = 0

                else:
                    no_improvement += 1

            if (
                best_result["hard"] == 0
                and best_result["soft"] == 0
            ):
                break

            if no_improvement >= self.patience:
                break

            self.create_new_population(results)

        runtime = time.time() - start_time

        return {
            "selection": self.selection_name,
            "crossover": self.crossover_name,
            "mutation": self.mutation_name,

            "best_solution": best_solution,
            "best_fitness": best_result["fitness"],

            "hard_violations": best_result["hard"],
            "soft_violations": best_result["soft"],
            "total_penalty": best_result["penalty"],

            "generations": actual_generations,
            "best_found_generation": best_found_generation,

            "runtime": runtime,
            "diversity": self.calculate_diversity(),

            "best_history": best_history,
            "average_history": average_history
        }
