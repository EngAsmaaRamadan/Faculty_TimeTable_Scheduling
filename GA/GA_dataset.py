from pathlib import Path
import random
from copy import deepcopy
import sys

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

sys.path.append(str(ROOT_DIR / "Data Model"))
sys.path.append(str(ROOT_DIR / "MA"))

from data_model import Dataset

from evaluator import LectureGene

from loader import load_dataset
from dataset_io import load_json

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = str(BASE_DIR.parent / "Data Model" / "data" / "small.json")

POPULATION_SIZE = 50


def load_ga_dataset(dataset_path=None):
    file_to_load = dataset_path if dataset_path else DATASET_FILE

    if file_to_load.lower().endswith(".json"):
        return load_json(file_to_load)
    return load_dataset(file_to_load)

def get_group_courses(group):
    return group.course_ids


def build_events(dataset):
    events = []

    for key, lecture_count in dataset.lecturer_course_requirements.items():
        lecturer_id, course_id = key

        groups_for_course = []
        for group in dataset.groups:
            if course_id in group.course_ids:
                groups_for_course.append(str(group.id))

        if not groups_for_course:
            groups_for_course = [str(course_id)]

        lectures_per_group = lecture_count // len(groups_for_course)

        for group_id in groups_for_course:
            for _ in range(lectures_per_group):
                events.append({
                    "course_id": str(course_id),
                    "lecturer_id": str(lecturer_id),
                    "batch_id": group_id
                })

    return events

def create_random_chromosome(dataset, events):
    chromosome = []

    days = list(range(dataset.days))
    timeslots = list(range(dataset.slots_per_day))
    if not dataset.rooms:
        raise ValueError("No rooms found in dataset.")

    course_sizes = {str(c.id): int(c.num_students) for c in dataset.courses}

    for event in events:
        course_id = str(event["course_id"])
        required = course_sizes.get(course_id, 0)
        suitable_rooms = [r for r in dataset.rooms if int(r.capacity) >= required]
        if not suitable_rooms:
            raise ValueError(
                f"No room can fit course {course_id}: {required} students. "
                "Please increase a room capacity or add a larger room in the dataset."
            )
        gene = LectureGene(
            course_id=course_id,
            lecturer_id=event["lecturer_id"],
            batch_id=event["batch_id"],
            room_id=str(random.choice(suitable_rooms).id),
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

    return population

def get_ga_resources(dataset):
    days = list(range(dataset.days))
    timeslots = list(range(dataset.slots_per_day))
    room_ids = [str(room.id) for room in dataset.rooms]

    return days, timeslots, room_ids


def get_valid_combinations(dataset):
    course_groups = {}
    for group in dataset.groups:
        for course_id in group.course_ids:
            course_groups.setdefault(str(course_id), set()).add(str(group.id))

    valid_pairs = set()
    course_ids = list(course_groups.keys())

    for i in range(len(course_ids)):
        for j in range(i + 1, len(course_ids)):
            course1, course2 = course_ids[i], course_ids[j]
            if course_groups[course1].isdisjoint(course_groups[course2]):
                valid_pairs.add(tuple(sorted((course1, course2))))

    return valid_pairs


def get_conflicting_pairs(dataset):
    course_groups = {}
    for group in dataset.groups:
        for course_id in group.course_ids:
            course_groups.setdefault(str(course_id), set()).add(str(group.id))

    pairs = set()
    ids = list(course_groups.keys())
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            if not course_groups[a].isdisjoint(course_groups[b]):
                pairs.add(tuple(sorted((a, b))))
    return pairs

def get_suitable_rooms(dataset):
    sizes = {str(c.id): int(c.num_students) for c in dataset.courses}
    result = {}
    for course_id, required in sizes.items():
        result[course_id] = [
            str(r.id) for r in dataset.rooms if int(r.capacity) >= required
        ]
        if not result[course_id]:
            raise ValueError(f"No room fits course {course_id} ({required} students)")
    return result