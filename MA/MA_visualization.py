import matplotlib.pyplot as plt

path = "./experiments_results/"

def plot_convergence(result):
    plt.figure(figsize=(8,5))
    plt.plot(result["best_history"], label="Best")
    plt.plot(result["average_history"], label="Average")
    if "soft_history" in result:
        plt.plot(result["soft_history"], label="Best soft violations", linestyle="--")
    plt.title(f"{result['selection']} + {result['crossover']} + {result['mutation']}")
    plt.xlabel("Generation"); plt.ylabel("Value")
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()