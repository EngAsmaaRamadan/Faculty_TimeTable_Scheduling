"""
Member 4 - tests for the MA part.
Run:  python test_MA.py
"""

import random

import GA_dataset
from GA_dataset import (load_ga_dataset, create_initial_population,
                        get_ga_resources, get_valid_combinations)
from evaluator import TimetableEvaluator, LectureGene
from MA_delta import DeltaState
from MA_local_search import hill_climbing, random_move, find_conflicting_genes
from MA_engine import MemeticAlgorithm


def setup(dataset_file="data/medium.json"):
    GA_dataset.DATASET_FILE = dataset_file
    dataset = load_ga_dataset()
    days, timeslots, room_ids = get_ga_resources(dataset)
    evaluator = TimetableEvaluator(valid_combinations=get_valid_combinations(dataset))
    population = create_initial_population(dataset, 10)
    return evaluator, population, days, timeslots, room_ids


def test_delta_matches_evaluator():
    """Delta evaluation must give the same numbers as evaluator.py."""
    random.seed(1)
    evaluator, population, days, timeslots, room_ids = setup()

    chromosome = list(population[0])
    state = DeltaState(chromosome, evaluator.valid_combinations)

    for _ in range(500):
        index = random.randrange(len(chromosome))
        for i, new_gene in random_move(chromosome, index, days, timeslots, room_ids):
            chromosome[i] = new_gene
            state.set_gene(i, new_gene)

        _, details = evaluator.calculate_fitness(chromosome)
        assert state.key() == (details["hard_violations"], details["soft_violations"])

    print("OK  delta evaluation matches evaluator.py (500 random moves)")


def test_local_search_never_worse():
    """Hill climbing must never return a worse timetable."""
    random.seed(2)
    evaluator, population, days, timeslots, room_ids = setup()

    for chromosome in population:
        _, before = evaluator.calculate_fitness(chromosome)
        improved, _ = hill_climbing(chromosome, evaluator, days, timeslots,
                                    room_ids, max_steps=20)
        _, after = evaluator.calculate_fitness(improved)

        assert (after["hard_violations"], after["soft_violations"]) <= \
               (before["hard_violations"], before["soft_violations"])
        assert len(improved) == len(chromosome)

    print("OK  local search never makes a timetable worse")


def test_local_search_repairs_clash():
    """A timetable with one obvious clash should be repaired."""
    random.seed(3)
    evaluator = TimetableEvaluator(valid_combinations=set())

    timetable = [
        LectureGene("C1", "L1", "B1", "R1", day=0, timeslot=0),
        LectureGene("C2", "L1", "B2", "R2", day=0, timeslot=0),  # lecturer clash
    ]
    assert find_conflicting_genes(timetable) != []

    repaired, _ = hill_climbing(timetable, evaluator, [0, 1], [0, 1, 2],
                                ["R1", "R2"], max_steps=20)
    _, details = evaluator.calculate_fitness(repaired)

    assert details["hard_violations"] == 0
    print("OK  local search repairs a lecturer clash")


def test_courses_and_lecturers_unchanged():
    """Local search may move lectures, never change who/what they are."""
    random.seed(4)
    evaluator, population, days, timeslots, room_ids = setup()

    original = population[0]
    improved, _ = hill_climbing(original, evaluator, days, timeslots,
                                room_ids, max_steps=30)

    def identity(ch):
        return sorted((g.course_id, g.lecturer_id, g.batch_id) for g in ch)

    assert identity(original) == identity(improved)
    print("OK  every course / lecturer / batch is still scheduled exactly once")


def test_ma_runs():
    random.seed(5)
    evaluator, population, days, timeslots, room_ids = setup("data/small.json")

    ma = MemeticAlgorithm(evaluator, population, days, timeslots, room_ids,
                          "Tournament", "Uniform", "Random",
                          generations=20, local_search_steps=5)
    result = ma.run()

    assert result["algorithm"] == "MA"
    assert result["best_solution"] is not None
    print("OK  MA runs end to end:", result["hard_violations"], "hard,",
          result["soft_violations"], "soft")


if __name__ == "__main__":
    test_delta_matches_evaluator()
    test_local_search_never_worse()
    test_local_search_repairs_clash()
    test_courses_and_lecturers_unchanged()
    test_ma_runs()
    print("\nAll MA tests passed.")
