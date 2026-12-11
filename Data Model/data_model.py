from dataclasses import dataclass, field


@dataclass
class Lecturer:
    id: str


@dataclass
class Course:
    id: str
    num_students: int
    min_distinct_days: int = 1


@dataclass
class Room:
    id: str
    capacity: int


@dataclass
class StudentGroup:
    id: str
    course_ids: list


@dataclass
class Dataset:
    name: str
    days: int
    slots_per_day: int
    lecturers: list
    courses: list
    rooms: list
    groups: list
    lecturer_course_requirements: dict
    forbidden_slots: list = field(default_factory=list)