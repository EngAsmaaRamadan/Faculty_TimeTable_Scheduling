# Faculty Timetable Scheduling using a Genetic Algorithm and a Memetic Algorithm

AI310 / CS361 Artificial Intelligence, Project #23.

This project builds a weekly faculty timetable and improves it with two evolutionary
algorithms: a Genetic Algorithm (GA) and a Memetic Algorithm (MA, a GA with a local
search step). Both are compared against two simple baselines.

## What the code does

- Loads a timetable instance: courses, lecturers, rooms, student groups, time slots.
- Represents one timetable as a chromosome: one gene per lecture event, holding the
  course, lecturer, student group, room, day and time slot.
- Scores every timetable with a fitness function: hard constraints (lecturer, student
  group and room clashes) are penalised far more heavily than soft constraints
  (idle gaps and invalid course combinations).
- Searches for better timetables with the baselines, the GA and the MA.
- Runs the comparison and writes the tables and plots.

## Requirements

- Python 3.12
- matplotlib

## How to run

Open a terminal in the folder that contains the source files and run:

    python experiments.py

The run writes everything into the `experiments_results` folder:

- `summary.csv`: one row per run, with hard violations, soft violations, fitness and runtime
- `comparison_small.png` and `comparison_medium.png`: violations per method
- `convergence_small.png` and `convergence_medium.png`: best fitness per generation

## Datasets

The `data` folder holds:

- `comp01.ctt`: the real instance comp01 from the Second International Timetabling
  Competition (ITC-2007), Track 3 (Curriculum-Based Course Timetabling)
- `comp01.json`: the same instance converted to our shared JSON format
- `small.json`, `medium.json`, `large.json`: generated instances (fixed seed 42)

To rebuild the generated datasets, run:

    python make_data.py

## Files

- `data_model.py`: the entity classes and the Dataset object
- `loader.py`, `dataset_io.py`: reading the ITC-2007 files and saving/loading JSON
- `generator.py`, `make_data.py`: generating the small, medium and large instances
- `matrix.py`: the course requirements matrix
- `validate.py`, `test_generator.py`, `test_loader.py`: validation and unit tests
- `evaluator.py`: the fitness function (hard and soft constraints)
- `GA_engine.py`, `GA_operators.py`, `GA_dataset.py`, `GA_experiments.py`,
  `GA_visualization.py`, `run_GA.py`: the Genetic Algorithm
- `MA_engine.py`, `MA_local_search.py`, `MA_delta.py`: the Memetic Algorithm
- `baseline.py`: the Random and Greedy baselines
- `experiments.py`: runs the comparison and produces the results

repo link: https://github.com/EngAsmaaRamadan/Faculty_TimeTable_Scheduling
