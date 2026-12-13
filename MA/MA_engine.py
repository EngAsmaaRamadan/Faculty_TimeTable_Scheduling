"""
Member 4 - Memetic Algorithm (MA) Engine
=========================================

The MA = the team's Genetic Algorithm (GA_engine.py) + a local search
phase (MA_local_search.py).

In every generation:
    selection -> crossover -> mutation      (inherited from the GA)
    -> local search on the new children     (added by the MA)
    -> evaluation, elitism, stopping rules  (inherited from the GA)

Because MemeticAlgorithm inherits from GeneticAlgorithm, it uses the same
chromosome encoding, the same operators, the same fitness function and the
same stopping rules. The only difference between the two algorithms is the
local search, so the GA vs MA comparison is fair.

With local_search_steps=0 the MA behaves exactly like the GA.
"""

import random
import time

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
        use_delta_evaluation=False
    ):
        """
        Extra MA parameters:
            local_search_steps:  hill-climbing steps applied to a child
            local_search_rate:   probability that a child gets local search
                                 (1.0 = every child, 0.5 = half of them)
            neighbours_per_step: neighbour moves tried in each step
            use_delta_evaluation: fast delta scoring in local search
                                  (False = use evaluator.py for every move)
        """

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
            patience=patience
        )

        self.local_search_steps = local_search_steps
        self.local_search_rate = local_search_rate
        self.neighbours_per_step = neighbours_per_step
        self.use_delta_evaluation = use_delta_evaluation

        self.local_search_evaluations = 0
        self.local_search_improvements = 0
        self.local_search_time = 0.0

    def apply_local_search(self):
        """Run hill climbing on the children of the new generation.

        The first two individuals are the elites copied by the GA engine,
        so they are skipped (they were already improved earlier).
        """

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
                suitable_room_ids=getattr(self, "suitable_room_ids", None)
            )

            self.population[i] = improved
            self.local_search_evaluations += stats["evaluations"]
            self.local_search_improvements += stats["improvements"]

        self.local_search_time += time.time() - start

    def create_new_population(self, results):
        # 1) GA part: selection, crossover, mutation, elitism
        super().create_new_population(results)

        # 2) MA part: local search on the new children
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
