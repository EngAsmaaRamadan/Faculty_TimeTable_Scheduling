from loader import load_dataset
from generator import generate_dataset
from dataset_io import save_json, load_json
from validate import validate_dataset


sizes = {
    "small": (8, 5, 3, 4),
    "medium": (30, 20, 6, 12),
    "large": (80, 50, 12, 30),
}

datasets = {
    "comp01": load_dataset("data/comp01.ctt")
}

for label, (nc, nl, nr, ng) in sizes.items():
    datasets[label] = generate_dataset(nc, nl, nr, ng, seed=42)

for label, ds in datasets.items():
    path = f"data/{label}.json"

    save_json(ds, path)
    restored = load_json(path)

    problems = validate_dataset(restored)

    assert restored == ds, f"{label} data changed after saving and loading"
    assert len(problems) == 0, problems

    print(
        label,
        "| saved:", path,
        "| round trip equal:", restored == ds,
        "| problems:", len(problems)
    )