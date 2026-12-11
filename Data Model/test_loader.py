from loader import load_dataset
from validate import validate_dataset
from matrix import requirements_matrix


ds = load_dataset("data/comp01.ctt")

print("Name:", ds.name)
print("Days:", ds.days)
print("Slots per day:", ds.slots_per_day)
print("Courses:", len(ds.courses))
print("Lecturers:", len(ds.lecturers))
print("Rooms:", len(ds.rooms))
print("Groups:", len(ds.groups))
print("Forbidden slots:", len(ds.forbidden_slots))

total_lectures = sum(ds.lecturer_course_requirements.values())
print("Total lectures per week:", total_lectures)

problems = validate_dataset(ds)

print("Problems found:", len(problems))

for problem in problems:
    print(" -", problem)

assert len(ds.courses) == 30
assert len(ds.lecturers) == 24
assert len(ds.rooms) == 6
assert len(ds.groups) == 14
assert len(ds.forbidden_slots) == 53
assert total_lectures == 160
assert len(problems) == 0, problems

m = requirements_matrix(ds)

print("Matrix shape:", m.shape)
print("Matrix total lectures:", m.values.sum())

assert m.shape == (24, 30)
assert m.values.sum() == 160

m.to_csv("data/comp01_matrix.csv")

print("Loader test: Passed")