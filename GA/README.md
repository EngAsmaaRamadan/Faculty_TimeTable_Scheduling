# Genetic Algorithm - Faculty Timetable Scheduling

## Project Part

This folder contains Genetic Algorithm implementation.

## Files

- ga_operators.py:
     Selection, Crossover and Mutation methods.
- ga_dataset.py:
     Dataset loading and initial population creation.
- ga_engine.py:
     Genetic Algorithm implementation.
- ga_experiments.py:
     Runs and compares all combinations.
- ga_visualization.py:
     Comparison and convergence charts.
- requirements.txt:
     Required libraries.

## Selection Methods

1. Roulette Selection
2. Tournament Selection
3. Rank Selection

## Crossover Methods

1. One Point Crossover
2. Two Point Crossover
3. Uniform Crossover

## Mutation Methods

1. Random Mutation
2. Time Only Mutation
3. Room Only Mutation
4. Swap Mutation

Total combinations:

3 Selection x 3 Crossover x 4 Mutation = 36 combinations.

## Initial Population

A new random initial population is generated every time a complete experiment is started.

All 36 combinations use the same initial population.

Each combination receives its own copy, so experiments do not change the original population.

## Dataset

Change DATASET_FILE in ga_dataset.py.

Example:

DATASET_FILE = "data/small.json"

The code supports JSON datasets through dataset_io.load_json and other supported dataset files through loader.load_dataset.

## Crossover Rate

The crossover rate can be changed when calling:

results = run_dataset_experiments(crossover_rate=0.85)

## Run Experiments

Run from 
- run_GA.py:

## Evaluation Results

The experiments display:

- Selection method
- Crossover method
- Mutation method
- Actual generations completed
- Generation where the best solution was found
- Runtime
- Best fitness
- Hard violations
- Soft violations
- Total penalty
- Population diversity

The results also identify:

- Best quality combination
- Fastest combination
- Combination with the fewest generations