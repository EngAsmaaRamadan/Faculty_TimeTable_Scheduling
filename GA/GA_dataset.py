import random
from copy import deepcopy

from data_model import Dataset

from evaluator import LectureGene

from loader import load_dataset
from dataset_io import load_json


DATASET_FILE = "data/small.json"

POPULATION_SIZE = 50

def load_ga_dataset():
    if DATASET_FILE.lower().endswith(".json"):
        return load_json(DATASET_FILE)

    return load_dataset(DATASET_FILE)

def get_group_courses(group):
    return group.course_ids

def build_events(dataset):
    events = []

    for key, lecture_count in dataset.lecturer_course_requirements.items():

        lecturer_id, course_id = key

        group_ids = []

        for group in dataset.groups:
            if course_id in group.course_ids:
                group_ids.append(str(group.id))

        if group_ids:
            batch_id = "|".join(sorted(group_ids))
        else:
            batch_id = str(course_id)

        for _ in range(lecture_count):
            events.append({
                "course_id": str(course_id),
                "lecturer_id": str(lecturer_id),
                "batch_id": batch_id
            })

    return events

def create_random_chromosome(dataset, events):
    chromosome = []

    days = list(range(dataset.days))
    timeslots = list(range(dataset.slots_per_day))
    room_ids = [str(room.id) for room in dataset.rooms]

    if not room_ids:
        raise ValueError("No rooms found in dataset.")

    for event in events:
        gene = LectureGene(
            course_id=event["course_id"],
            lecturer_id=event["lecturer_id"],
            batch_id=event["batch_id"],
            room_id=random.choice(room_ids),
            day=random.choice(days),
            timeslot=random.choice(timeslots)
        )
        chromosome.append(gene)

    return chromosome

def create_initial_population(dataset, population_size=POPULATION_SIZE):
    events = build_events(dataset)

    if not events:
        raise ValueError("No lecture events found.")

    population = []

    for _ in range(population_size):
        chromosome = create_random_chromosome(dataset, events)
        population.append(chromosome)

    return deepcopy(population)

def get_ga_resources(dataset):
    days = list(range(dataset.days))
    timeslots = list(range(dataset.slots_per_day))
    room_ids = [str(room.id) for room in dataset.rooms]

    return days, timeslots, room_ids

def get_valid_combinations(dataset):
    valid_pairs = set()

    course_groups = {}

    for group in dataset.groups:
        for course_id in group.course_ids:
            course_groups.setdefault(str(course_id), set()).add( str(group.id) )

    course_ids = list(course_groups.keys())

    for i in range(len(course_ids)):
        for j in range(i + 1, len(course_ids)):

            course1 = course_ids[i]
            course2 = course_ids[j]

            if course_groups[course1].isdisjoint( course_groups[course2] ):
                valid_pairs.add( tuple(sorted((course1, course2))) )

    return valid_pairs
