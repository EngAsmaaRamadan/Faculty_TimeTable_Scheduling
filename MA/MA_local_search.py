"""
Member 4 - Memetic Algorithm (MA): Local Search
================================================

Conflict-directed hill climbing used by the MA to improve ("repair")
each child produced by the GA operators.

One local search step:
    1. Find the genes (lecture events) that are in a hard clash
       (same lecturer, same student batch, or same room at the same time).
    2. Pick one of them at random. If there are no clashes left, pick any
       gene at random, so the search can still reduce soft violations.
    3. Try a few neighbour moves for that gene:
         - "time":      move it to another (day, timeslot)
         - "room":      move it to another room
         - "time_room": change both
         - "swap":      swap its (day, timeslot, room) with another lecture
    4. Keep the best neighbour only if it is better than the current
       timetable (hill climbing). Otherwise keep the timetable as it is.

"Better" uses the same order as the GA engine: fewer hard violations
first, then fewer soft violations.

Moves are scored with delta evaluation (MA_delta.py) for speed, or with
the team's TimetableEvaluator (evaluator.py) when use_delta=False.
"""

import random
from collections import defaultdict
from dataclasses import replace

try:
    from MA_delta import DeltaState
except ImportError:
    from .MA_delta import DeltaState


def quality_key(details):
    # Same ordering as GeneticAlgorithm.sort_population: hard first, then soft
    return (details["hard_violations"], details["soft_violations"])


def find_conflicting_genes(chromosome, evaluator=None):
    """Return indexes involved in clashes or invalid room/time assignments."""

    lecturer_slots = defaultdict(list)
    batch_slots = defaultdict(list)
    room_slots = defaultdict(list)

    for index, gene in enumerate(chromosome):
        time_key = (gene.day, gene.timeslot)
        lecturer_slots[(gene.lecturer_id, time_key)].append(index)
        batch_slots[(gene.batch_id, time_key)].append(index)
        room_slots[(gene.room_id, time_key)].append(index)

    conflicting = set()
    for slots in (lecturer_slots, batch_slots, room_slots):
        for indexes in slots.values():
            if len(indexes) > 1:
                conflicting.update(indexes)

    if evaluator is not None:
        for index, gene in enumerate(chromosome):
            required = evaluator.course_sizes.get(str(gene.course_id), 0)
            capacity = evaluator.room_capacities.get(str(gene.room_id), 0)
            forbidden = (str(gene.course_id), int(gene.day), int(gene.timeslot))
            if capacity < required or forbidden in evaluator.forbidden_slots:
                conflicting.add(index)

    return list(conflicting)


def random_move(chromosome, index, days, timeslots, room_ids, suitable_room_ids=None):
    """Return one neighbour move as a list of (gene_index, new_gene)."""

    gene = chromosome[index]
    allowed_rooms = (suitable_room_ids or {}).get(gene.course_id, room_ids)
    move = random.choice(["time", "room", "time_room", "swap"])

    if move == "time":
        return [(index, replace(gene, day=random.choice(days),
                                timeslot=random.choice(timeslots)))]

    if move == "room":
        return [(index, replace(gene, room_id=random.choice(allowed_rooms)))]

    if move == "time_room":
        return [(index, replace(gene, day=random.choice(days),
                                timeslot=random.choice(timeslots),
                                room_id=random.choice(allowed_rooms)))]

    # swap the place (day, timeslot, room) of two lectures
    other = random.randrange(len(chromosome))
    other_gene = chromosome[other]
    if other == index:
        return []

    return [
        (index, replace(gene, day=other_gene.day, timeslot=other_gene.timeslot)),
        (other, replace(other_gene, day=gene.day, timeslot=gene.timeslot)),
    ]


def _try_move_delta(state, move):
    """Apply a move, read the new score, then undo it."""
    old = [(i, state.genes[i]) for i, _ in move]
    for i, new_gene in move:
        state.set_gene(i, new_gene)
    key = state.key()
    for i, old_gene in reversed(old):
        state.set_gene(i, old_gene)
    return key


def _try_move_full(chromosome, move, evaluator):
    neighbour = chromosome[:]
    for i, new_gene in move:
        neighbour[i] = new_gene
    _, details = evaluator.calculate_fitness(neighbour)
    return quality_key(details)

def hill_climbing(
    chromosome,
    evaluator,
    days,
    timeslots,
    room_ids,
    max_steps=10,
    neighbours_per_step=8,
    use_delta=True,
    suitable_room_ids=None
):
    """
    Improve one timetable with conflict-directed hill climbing.

    Args:
        chromosome: list of LectureGene (one timetable)
        evaluator: TimetableEvaluator from evaluator.py
        days, timeslots, room_ids: the values a gene is allowed to take
        max_steps: number of local search steps (the main MA parameter)
        neighbours_per_step: how many neighbour moves are tried per step
        use_delta: True = fast delta evaluation, False = full evaluator

    Returns:
        (improved_chromosome, stats) with "evaluations" and "improvements".
    """

    current = list(chromosome)
    if not current:
        return current, {"evaluations": 0, "improvements": 0}

    if use_delta:
        state = DeltaState(
            current,
            valid_combinations=evaluator.valid_combinations,
            course_sizes=evaluator.course_sizes,
            room_capacities=evaluator.room_capacities,
            forbidden_slots=evaluator.forbidden_slots,
            conflicting_pairs=evaluator.conflicting_pairs
        )
        current_key = state.key()
    else:
        _, details = evaluator.calculate_fitness(current)
        current_key = quality_key(details)
    # -----------------------------------------------------------------

    evaluations = 1
    improvements = 0

    for _ in range(max_steps):

        if current_key == (0, 0):   # perfect timetable
            break

        conflicting = find_conflicting_genes(current, evaluator)
        index = random.choice(conflicting) if conflicting else random.randrange(len(current))

        best_move = None
        best_key = current_key

        for _ in range(neighbours_per_step):
            move = random_move(current, index, days, timeslots, room_ids, suitable_room_ids)
            if not move:
                continue

            if use_delta:
                key = _try_move_delta(state, move)
            else:
                key = _try_move_full(current, move, evaluator)
            evaluations += 1

            if key < best_key:
                best_key = key
                best_move = move

        # Hill climbing: accept only an improvement
        if best_move is not None:
            for i, new_gene in best_move:
                current[i] = new_gene
                if use_delta:
                    state.set_gene(i, new_gene)
            current_key = best_key
            improvements += 1

    return current, {"evaluations": evaluations, "improvements": improvements}
