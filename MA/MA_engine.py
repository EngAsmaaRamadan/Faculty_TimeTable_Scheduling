#<-->all class
"""import random, time
import sys
import os

# Fix paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "Data Model"))
sys.path.insert(0, os.path.join(ROOT, "MA"))
sys.path.insert(0, os.path.join(ROOT, "GA"))

from GA_engine import GeneticAlgorithm
from dataclasses import replace

class MemeticAlgorithm(GeneticAlgorithm):
    def __init__(self, *args, local_search_steps=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.local_search_steps = local_search_steps

    def local_search(self, chromosome):
        best = chromosome[:]
        _, det = self.evaluator.calculate_fitness(best)
        best_score = det["hard_violations"] * 1000 + det["soft_violations"]

        for _ in range(self.local_search_steps):
            i = random.randrange(len(best))
            gene = best[i]
            candidate = replace(
                gene,
                day=random.choice(self.days),
                timeslot=random.choice(self.timeslots),
            )
            trial = best[:i] + [candidate] + best[i+1:]
            _, det = self.evaluator.calculate_fitness(trial)
            score = det["hard_violations"] * 1000 + det["soft_violations"]
            if score < best_score:
                best, best_score = trial, score
        return best

    def create_new_population(self, results):
        super().create_new_population(results)
        half = len(self.population) // 2
        for i in range(half):
            self.population[i] = self.local_search(self.population[i])"""

import random
import time
from copy import deepcopy

try:
    from GA_engine import GeneticAlgorithm
    from MA_local_search import hill_climbing
except ImportError:
    from ..GA.GA_engine import GeneticAlgorithm
    from .MA_local_search import hill_climbing


class MemeticAlgorithm(GeneticAlgorithm):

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
        local_search_steps=10,
        local_search_rate=0.5,
        neighbours_per_step=8,
        use_delta_evaluation=False,
        **kwargs
    ):
        super().__init__(
            evaluator=evaluator,
            initial_population=initial_population,
            days=days,
            timeslots=timeslots,
            room_ids=room_ids,
            selection_name=selection_name,
            crossover_name=crossover_name,
            mutation_name=mutation_name,
            crossover_rate=crossover_rate,
            generations=generations,
            mutation_rate=mutation_rate,
            patience=patience,
            **kwargs
        )

        self.local_search_steps = local_search_steps
        self.local_search_rate = local_search_rate
        self.neighbours_per_step = neighbours_per_step
        self.use_delta_evaluation = use_delta_evaluation

        self.local_search_evaluations = 0
        self.local_search_improvements = 0
        self.local_search_time = 0.0

    def apply_local_search(self):
        if self.local_search_steps <= 0:
            return

        start = time.time()
        elite_count = min(2, len(self.population))

        for i in range(elite_count, len(self.population)):
            if random.random() >= self.local_search_rate:
                continue

            improved, stats = hill_climbing(
                self.population[i],
                self.evaluator,
                self.days,
                self.timeslots,
                self.room_ids,
                max_steps=self.local_search_steps,
                neighbours_per_step=self.neighbours_per_step,
                use_delta=self.use_delta_evaluation,
                suitable_room_ids=getattr(self, "suitable_rooms", None)
            )

            self.population[i] = improved
            self.local_search_evaluations += stats["evaluations"]
            self.local_search_improvements += stats["improvements"]

        self.local_search_time += time.time() - start

    def create_new_population(self, results):
        super().create_new_population(results)
        self.apply_local_search()

    def run(self):
        result = super().run()

        result["algorithm"] = "MA" if self.local_search_steps > 0 else "GA"
        result["local_search_steps"] = self.local_search_steps
        result["local_search_rate"] = self.local_search_rate
        result["neighbours_per_step"] = self.neighbours_per_step
        result["local_search_evaluations"] = self.local_search_evaluations
        result["local_search_improvements"] = self.local_search_improvements
        result["local_search_time"] = self.local_search_time

        return result