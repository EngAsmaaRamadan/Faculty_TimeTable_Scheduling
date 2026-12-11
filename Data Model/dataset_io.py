import json
from dataclasses import asdict
from data_model import Lecturer, Course, Room, StudentGroup, Dataset


def save_json(ds, path):
    data = {
        "name": ds.name,
        "days": ds.days,
        "slots_per_day": ds.slots_per_day,
        "lecturers": [asdict(x) for x in ds.lecturers],
        "courses": [asdict(x) for x in ds.courses],
        "rooms": [asdict(x) for x in ds.rooms],
        "groups": [asdict(x) for x in ds.groups],
        "lecturer_course_requirements": [
            [lecturer_id, course_id, num_lectures]
            for (lecturer_id, course_id), num_lectures
            in ds.lecturer_course_requirements.items()
        ],
        "forbidden_slots": [list(x) for x in ds.forbidden_slots],
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)

    return Dataset(
        name=d["name"],
        days=d["days"],
        slots_per_day=d["slots_per_day"],
        lecturers=[Lecturer(**x) for x in d["lecturers"]],
        courses=[Course(**x) for x in d["courses"]],
        rooms=[Room(**x) for x in d["rooms"]],
        groups=[StudentGroup(**x) for x in d["groups"]],
        lecturer_course_requirements={
            (lecturer_id, course_id): num_lectures
            for lecturer_id, course_id, num_lectures
            in d["lecturer_course_requirements"]
        },
        forbidden_slots=[tuple(x) for x in d["forbidden_slots"]],
    )