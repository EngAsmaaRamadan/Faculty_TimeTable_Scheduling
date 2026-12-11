def validate_dataset(ds):
    errors = []

    course_ids = {c.id for c in ds.courses}
    lecturer_ids = {l.id for l in ds.lecturers}

    max_capacity = max((r.capacity for r in ds.rooms), default=0)

    if not ds.rooms:
        errors.append("Dataset has no rooms")

    if ds.days <= 0 or ds.slots_per_day <= 0:
        errors.append("Invalid timetable dimensions")

    for g in ds.groups:
        for cid in g.course_ids:
            if cid not in course_ids:
                errors.append(f"Group {g.id} has unknown course {cid}")

    lecturers_per_course = {}

    for (lid, cid), num_lectures in ds.lecturer_course_requirements.items():
        if lid not in lecturer_ids:
            errors.append(f"Unknown lecturer {lid}")

        if cid not in course_ids:
            errors.append(f"Unknown course {cid}")

        if num_lectures <= 0:
            errors.append(f"Non-positive lectures for {lid}, {cid}")

        lecturers_per_course.setdefault(cid, set()).add(lid)

    for cid in course_ids:
        assigned_lecturers = lecturers_per_course.get(cid, set())

        if len(assigned_lecturers) == 0:
            errors.append(f"Course {cid} has no lecturer")

        elif len(assigned_lecturers) > 1:
            errors.append(f"Course {cid} has more than one lecturer")

    for c in ds.courses:
        if ds.rooms and c.num_students > max_capacity:
            errors.append(f"Course {c.id} does not fit in any room")

    for cid, day, period in ds.forbidden_slots:
        if cid not in course_ids:
            errors.append(f"Forbidden slot for unknown course {cid}")

        if not (0 <= day < ds.days and 0 <= period < ds.slots_per_day):
            errors.append(f"Forbidden slot out of range: {cid} {day} {period}")

    total_lectures = sum(ds.lecturer_course_requirements.values())
    total_capacity = ds.days * ds.slots_per_day * len(ds.rooms)

    if total_lectures > total_capacity:
        errors.append(f"{total_lectures} lectures but only {total_capacity} room-slots")

    return errors