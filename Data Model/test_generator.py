from generator import generate_dataset
from validate import validate_dataset


test_cases = [
    ("Small", 8, 5, 3, 4),
    ("Medium", 30, 20, 6, 12),
    ("Large", 80, 50, 12, 30)
]


for name, courses, lecturers, rooms, groups in test_cases:

    ds = generate_dataset(
        n_courses=courses,
        n_lecturers=lecturers,
        n_rooms=rooms,
        n_groups=groups,
        seed=42
    )

    errors = validate_dataset(ds)

    assert len(ds.courses) == courses
    assert len(ds.lecturers) == lecturers
    assert len(ds.rooms) == rooms
    assert len(ds.groups) == groups

    assert len(errors) == 0, errors

    lecturers_per_course = {}

    for lecturer_id, course_id in ds.lecturer_course_requirements:
        lecturers_per_course.setdefault(course_id, set()).add(lecturer_id)

    assert len(lecturers_per_course) == courses

    for assigned_lecturers in lecturers_per_course.values():
        assert len(assigned_lecturers) == 1

    print(f"{name} Dataset: Passed")