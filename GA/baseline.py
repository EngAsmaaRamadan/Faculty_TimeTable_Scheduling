"""
Member 6 - Baselines: Random and Greedy
=======================================

A baseline is a simple solution we use as a reference point. We compare the
GA and the MA against it to show that the evolutionary algorithms do better.

1. Random
   Every lecture gets a random (day, timeslot, room). This is the worst way
   to build a timetable. We reuse the team's own `create_random_chromosome`
   from GA_dataset.py, so the comparison is fair.

2. Greedy
   We place the lectures one by one. For each lecture we look at every
   (day, timeslot, room) and keep the placement with:
       1. the fewest hard clashes with the lectures already placed,
       2. then the least used timeslot, so the timetable spreads out,
       3. then the smallest gap in that batch's day,
       4. then the smallest room that is big enough.
   Once a lecture is placed it is never moved again. That is the whole point:
   it is simple, fast and has no intelligence behind it.

Both baselines are scored with the team's `TimetableEvaluator`
(evaluator.py), the same fitness function the GA and the MA use.
"""

import random

from GA_dataset import (
    load_ga_dataset,
    build_events,
    create_random_chromosome,
    get_ga_resources,
    get_valid_combinations,
)
from evaluator import LectureGene, TimetableEvaluator


def make_evaluator(dataset):
    """Build the evaluator with the valid course combinations of the dataset."""
    return TimetableEvaluator(valid_combinations=get_valid_combinations(dataset))


def score(evaluator, chromosome):
    """Return (hard, soft, fitness) for one chromosome."""
    fitness, details = evaluator.calculate_fitness(chromosome)
    return details["hard_violations"], details["soft_violations"], fitness


# ------------------------------------------------------------------ Random

def run_random_baseline(dataset, evaluator, runs=10):
    """Build `runs` random timetables and score each one."""
    events = build_events(dataset)
    results = []

    for _ in range(runs):
        chromosome = create_random_chromosome(dataset, events)
        hard, soft, fitness = score(evaluator, chromosome)
        results.append({
            "algorithm": "Random",
            "hard": hard,
            "soft": soft,
            "fitness": fitness,
        })

    return results


# ------------------------------------------------------------------ Greedy

def run_greedy_baseline(dataset, evaluator):
    """Build one timetable greedily, then score it with the real evaluator."""
    events = build_events(dataset)
    days, timeslots, room_ids = get_ga_resources(dataset)

    capacity = {str(room.id): room.capacity for room in dataset.rooms}
    rooms_smallest_first = sorted(room_ids, key=lambda room: capacity[room])
    students = {str(course.id): course.num_students for course in dataset.courses}

    # what is already taken, so one clash check is a set lookup
    lecturer_busy = set()
    batch_busy = set()
    room_busy = set()

    # how many lectures are already in each timeslot (to spread the timetable)
    timeslot_usage = {}

    # the timeslots each batch already has on each day (to measure gaps)
    batch_day_slots = {}

    chromosome = []

    for event in events:
        course_id = event["course_id"]
        lecturer_id = event["lecturer_id"]
        batch_id = event["batch_id"]
        needed_seats = students.get(course_id, 0)

        best_gene = None
        best_key = None

        for day in days:
            taken = batch_day_slots.get((batch_id, day), [])

            for timeslot in timeslots:
                # soft: empty periods this placement would leave in the batch day
                gap_cost = 0
                for other in taken:
                    gap_cost += abs(other - timeslot) - 1

                for room_id in rooms_smallest_first:
                    hard = 0
                    if (lecturer_id, day, timeslot) in lecturer_busy:
                        hard += 1
                    if (batch_id, day, timeslot) in batch_busy:
                        hard += 1
                    if (room_id, day, timeslot) in room_busy:
                        hard += 1

                    key = (
                        hard,
                        timeslot_usage.get((day, timeslot), 0),
                        gap_cost,
                        0 if capacity[room_id] >= needed_seats else 1,
                        capacity[room_id],
                    )

                    if best_key is None or key < best_key:
                        best_key = key
                        best_gene = LectureGene(
                            course_id=course_id,
                            lecturer_id=lecturer_id,
                            batch_id=batch_id,
                            room_id=room_id,
                            day=day,
                            timeslot=timeslot,
                        )

        chromosome.append(best_gene)

        lecturer_busy.add((best_gene.lecturer_id, best_gene.day, best_gene.timeslot))
        batch_busy.add((best_gene.batch_id, best_gene.day, best_gene.timeslot))
        room_busy.add((best_gene.room_id, best_gene.day, best_gene.timeslot))
        timeslot_usage[(best_gene.day, best_gene.timeslot)] = (
            timeslot_usage.get((best_gene.day, best_gene.timeslot), 0) + 1
        )
        batch_day_slots.setdefault((best_gene.batch_id, best_gene.day), []).append(
            best_gene.timeslot
        )

    hard, soft, fitness = score(evaluator, chromosome)

    return [{
        "algorithm": "Greedy",
        "hard": hard,
        "soft": soft,
        "fitness": fitness,
    }], chromosome


# ------------------------------------------------------------------ main

if __name__ == "__main__":
    random.seed(42)

    dataset = load_ga_dataset()
    evaluator = make_evaluator(dataset)

    print("Dataset:", dataset.name)
    print("Lectures:", len(build_events(dataset)))
    print()

    random_results = run_random_baseline(dataset, evaluator, runs=10)
    greedy_results, _ = run_greedy_baseline(dataset, evaluator)

    print("Random (10 runs):")
    for row in random_results:
        print("  hard:", row["hard"], " soft:", row["soft"],
              " fitness: %.6f" % row["fitness"])

    print()
    print("Greedy:")
    for row in greedy_results:
        print("  hard:", row["hard"], " soft:", row["soft"],
              " fitness: %.6f" % row["fitness"])
