import pandas as pd


def requirements_matrix(ds):
    lecturer_ids = [l.id for l in ds.lecturers]
    course_ids = [c.id for c in ds.courses]

    matrix = pd.DataFrame(
        0,
        index=lecturer_ids,
        columns=course_ids
    )

    for (lecturer_id, course_id), num_lectures in ds.lecturer_course_requirements.items():
        matrix.loc[lecturer_id, course_id] = num_lectures

    return matrix