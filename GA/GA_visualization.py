import matplotlib.pyplot as plt

path = "./experiments_results/"
import os
os.makedirs("./experiments_results/", exist_ok=True)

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
    plt.savefig(path+'Runtime comparison.png')
    plt.show()

    # Generations comparison
    plt.figure(figsize=(14, 5))

    plt.bar(range(len(results)), generations)

    plt.title("Generations of All GA Combinations")
    plt.xlabel("Combination Number")
    plt.ylabel("Generations")

    plt.tight_layout()
    plt.savefig(path+'Generations comparison.png')
    plt.show()

    # Fitness comparison
    plt.figure(figsize=(14, 5))

    plt.bar(range(len(results)), fitness)

    plt.title("Best Fitness of All GA Combinations")
    plt.xlabel("Combination Number")
    plt.ylabel("Fitness")

    plt.tight_layout()
    plt.savefig(path+'Fitness comparison.png')

    plt.show()

def plot_convergence(result):
    plt.figure(figsize=(8,5))
    plt.plot(result["best_history"], label="Best")
    plt.plot(result["average_history"], label="Average")
    if "soft_history" in result:
        plt.plot(result["soft_history"], label="Best soft violations", linestyle="--")
    plt.title(f"{result['selection']} + {result['crossover']} + {result['mutation']}")
    plt.xlabel("Generation"); plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path + 'history.png')
    plt.show()