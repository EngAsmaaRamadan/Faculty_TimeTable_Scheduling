#<-->all class
import random, time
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
    def __init__(self, *args, local_search_steps=10,local_search_rate=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.local_search_steps = local_search_steps
        self.local_search_rate = local_search_rate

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
            self.population[i] = self.local_search(self.population[i])
