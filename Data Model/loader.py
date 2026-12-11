from data_model import Lecturer, Course, Room, StudentGroup, Dataset


def load_dataset(path):
    header = {}

    sections = {
        "COURSES": [],
        "ROOMS": [],
        "CURRICULA": [],
        "UNAVAILABILITY_CONSTRAINTS": [],
    }

    current = None

    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()

            if not line or line == "END.":
                continue

            if line.endswith(":") and line[:-1] in sections:
                current = line[:-1]

            elif current is None:
                key, value = line.split(":", 1)
                header[key.strip()] = value.strip()

            else:
                sections[current].append(line.split())

    courses = []
    lecturers = []
    seen_lecturers = set()
    lecturer_course_requirements = {}

    for course_id, teacher, lectures, min_days, students in sections["COURSES"]:
        courses.append(
            Course(
                id=course_id,
                num_students=int(students),
                min_distinct_days=int(min_days)
            )
        )

        if teacher not in seen_lecturers:
            seen_lecturers.add(teacher)
            lecturers.append(Lecturer(id=teacher))

        lecturer_course_requirements[(teacher, course_id)] = int(lectures)

    rooms = [
        Room(id=room_id, capacity=int(capacity))
        for room_id, capacity in sections["ROOMS"]
    ]

    groups = []

    for parts in sections["CURRICULA"]:
        group_id = parts[0]
        num_courses = int(parts[1])
        course_ids = parts[2:2 + num_courses]

        groups.append(
            StudentGroup(
                id=group_id,
                course_ids=course_ids
            )
        )

    forbidden_slots = [
        (course_id, int(day), int(period))
        for course_id, day, period in sections["UNAVAILABILITY_CONSTRAINTS"]
    ]

    return Dataset(
        name=header["Name"],
        days=int(header["Days"]),
        slots_per_day=int(header["Periods_per_day"]),
        lecturers=lecturers,
        courses=courses,
        rooms=rooms,
        groups=groups,
        lecturer_course_requirements=lecturer_course_requirements,
        forbidden_slots=forbidden_slots
    )