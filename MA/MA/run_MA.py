from MA_experiments import run_local_search_tuning

# Change DATASET_FILE in GA_dataset.py to choose small / medium / large / comp01
all_results, summary = run_local_search_tuning(
    steps_list=(0, 5, 10, 20, 40),
    runs=3,
    selection_name="Tournament",
    crossover_name="Uniform",
    mutation_name="Random"
)
