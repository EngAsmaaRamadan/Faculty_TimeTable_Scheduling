Dataset Details

The real dataset used in this project is comp01.ctt, an instance from the ITC 2007 – Track 3: Curriculum-Based Course Timetabling benchmark.

Source

- GitHub Repository: "Docheinstein/itc2007-cct" (https://github.com/Docheinstein/itc2007-cct)
- Dataset File: "comp01.ctt" (https://github.com/Docheinstein/itc2007-cct/blob/master/datasets%2Fcomp01.ctt)
- Instance Name: Fis0506-1
- Dataset Format: ".ctt" (ITC timetabling format)

Dataset Statistics

Attribute| Value
Courses| 30
Lecturers (Teachers)| 24
Rooms| 6
Days per week| 5
Periods per day| 6
Total weekly periods| 30
Student Curricula (Groups)| 14
Unavailability Constraints| 53
Total Lecture Events| 160

Dataset Structure

The ".ctt" file contains the following sections:

- Header: Provides the instance name and general timetable dimensions, such as the number of courses, rooms, days, periods, curricula, and constraints.
- COURSES: Each row contains:
  - "course_id": Unique course identifier.
  - "teacher_id": Lecturer assigned to the course.
  - "lectures": Number of lecture events required per week.
  - "min_days": Minimum number of different days across which the course lectures should be distributed.
  - "students": Number of students enrolled in the course.
- ROOMS: Contains room identifiers and their capacities.
- CURRICULA: Defines student curricula. Courses within the same curriculum share students and therefore cannot be scheduled at the same time.
- UNAVAILABILITY_CONSTRAINTS: Specifies course time slots in which a course cannot be scheduled, represented by "(course_id, day, period)".

Project Assumptions and Data Interpretation

1. Each course is assigned to exactly one lecturer, while a lecturer may teach multiple courses.
2. The "lectures" field represents the number of required lecture events per week, not necessarily the number of teaching hours.
3. Each lecture event is treated as an independent scheduling event that requires one time slot and one room.
4. The original ITC dataset specifies the number of lecture events but does not specify their duration.
5. "min_days" is stored as "min_distinct_days" in our data model and represents the minimum number of different days across which a course's lectures should be spread.
6. Days and periods are indexed starting from 0.
7. Student curricula are represented as "StudentGroup" objects in our project.

Dataset Usage in This Project

The original "comp01.ctt" file is parsed by "loader.py" and converted into our internal "Dataset" structure.

The loaded dataset is validated using "validate.py", and its lecturer-course requirements are represented as a matrix using "matrix.py".

The dataset is also saved as "data/comp01.json" to allow the other project modules to load it directly.