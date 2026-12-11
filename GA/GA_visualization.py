import matplotlib.pyplot as plt

def plot_all_combinations(results):

    names = [
        f"{r['selection']}\n{r['crossover']}\n{r['mutation']}"
        for r in results
    ]

    runtimes = [r["runtime"] for r in results]
    generations = [r["generations"] for r in results]
    fitness = [r["best_fitness"] for r in results]

    # Runtime comparison
    plt.figure(figsize=(14, 5))

    plt.bar(range(len(results)), runtimes)

    plt.title("Runtime of All GA Combinations")
    plt.xlabel("Combination Number")
    plt.ylabel("Runtime (seconds)")

    plt.tight_layout()
    plt.show()

    # Generations comparison
    plt.figure(figsize=(14, 5))

    plt.bar(range(len(results)), generations)

    plt.title("Generations of All GA Combinations")
    plt.xlabel("Combination Number")
    plt.ylabel("Generations")

    plt.tight_layout()
    plt.show()

    # Fitness comparison
    plt.figure(figsize=(14, 5))

    plt.bar(range(len(results)), fitness)

    plt.title("Best Fitness of All GA Combinations")
    plt.xlabel("Combination Number")
    plt.ylabel("Fitness")

    plt.tight_layout()
    plt.show()

def plot_convergence(result):

    plt.figure(figsize=(8, 5))

    plt.plot( result["best_history"], label="Best Fitness" )

    plt.plot( result["average_history"], label="Average Fitness" )

    plt.title( result["selection"] + " + " + result["crossover"] + " + " + result["mutation"] )

    plt.xlabel("Generation")
    plt.ylabel("Fitness")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
