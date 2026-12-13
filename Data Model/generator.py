import random
from data_model import Lecturer, Course, Room, StudentGroup, Dataset


def generate_dataset(
    n_courses, n_lecturers, n_rooms, n_groups,
    days=5, slots_per_day=6, seed=0
):

    if min(n_courses, n_lecturers, n_rooms, n_groups, days, slots_per_day) <= 0:
        raise ValueError("All dataset dimensions and counts must be positive")

    rng = random.Random(seed)
    week_slots = days * slots_per_day

    lecturers = [Lecturer(f"L{i + 1:03d}") for i in range(n_lecturers)]

    room_sizes = [20, 30, 40, 60, 100]
    rooms = [Room(f"R{i + 1:02d}", rng.choice(room_sizes)) for i in range(n_rooms)]

    max_capacity = max(r.capacity for r in rooms)

    courses = []
    lectures_of = {}

    for i in range(n_courses):
        cid = f"C{i + 1:03d}"
        num_lectures = rng.randint(2, 4)
        students = rng.choice([15, 25, 40, 60, 90, 130])
        students = min(students, max_capacity)

        if num_lectures == 1:
            min_days = 1
        else:
            min_days = rng.randint(1, num_lectures)

        courses.append(Course(cid, students, min_days))
        lectures_of[cid] = num_lectures

    course_ids = [course.id for course in courses]

    group_courses = [
        rng.sample(course_ids, min(rng.randint(3, 4), n_courses))
        for _ in range(n_groups)
    ]

    covered = {cid for group in group_courses for cid in group}
    for cid in course_ids:
        if cid not in covered:
            rng.choice(group_courses).append(cid)

    groups = [
        StudentGroup(f"G{i + 1:02d}", group)
        for i, group in enumerate(group_courses)
    ]

    course_to_groups = {}
    for group in groups:
        for cid in group.course_ids:
            course_to_groups.setdefault(cid, set()).add(group.id)

    load = {lecturer.id: 0 for lecturer in lecturers}
    lecturer_course_requirements = {}

    for course in courses:
        lecturer = min(
            lecturers,
            key=lambda lecturer: (load[lecturer.id], rng.random())
        )

        num_lectures_per_group = lectures_of[course.id]
        num_groups_for_course = len(course_to_groups.get(course.id, {course.id}))
        total_lectures = num_lectures_per_group * num_groups_for_course

        lecturer_course_requirements[(lecturer.id, course.id)] = total_lectures
        load[lecturer.id] += total_lectures

    forbidden_slots = set()
    for course in courses:
        if rng.random() < 0.15:
            for _ in range(rng.randint(2, 4)):
                forbidden_slots.add((
                    course.id,
                    rng.randrange(days),
                    rng.randrange(slots_per_day)
                ))
    forbidden_slots = sorted(forbidden_slots)

    total_lectures = sum(lecturer_course_requirements.values())
    total_capacity = week_slots * n_rooms

    if total_lectures > total_capacity:
        raise ValueError("Too many lectures for the available rooms and slots")

    if max(load.values()) > week_slots:
        raise ValueError("A lecturer has more lectures than slots in the week")

    for group in groups:
        group_lectures = 0
        for cid in group.course_ids:
            group_lectures += lectures_of[cid]

        if group_lectures > week_slots:
            raise ValueError(
                f"Group {group.id} has more lectures than slots in the week"
            )

    return Dataset(
        name=f"generated_{n_courses}c_seed{seed}",
        days=days,
        slots_per_day=slots_per_day,
        lecturers=lecturers,
        courses=courses,
        rooms=rooms,
        groups=groups,
        lecturer_course_requirements=lecturer_course_requirements,
        forbidden_slots=forbidden_slots
    )