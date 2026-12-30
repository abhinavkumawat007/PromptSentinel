from pathlib import Path
from datasets import load_dataset

OUTPUT = Path("data/raw")
OUTPUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "craftloop": "craftloop-ai/hinglish-prompt-injection",
    "shieldlm": "dmilush/shieldlm-prompt-injection",
}

for name, repo in DATASETS.items():

    print(f"\nDownloading {name}...")

    dataset = load_dataset(repo)

    for split_name, split_data in dataset.items():

        df = split_data.to_pandas()

        file_path = OUTPUT / f"{name}_{split_name}.csv"

        df.to_csv(file_path, index=False)

        print(f"Saved: {file_path}")
        print(f"Rows: {len(df):,}")
        print(f"Columns: {df.columns.tolist()}")

        if name == "craftloop":
            print(df["label"].value_counts())

        else:
            print(df["label_binary"].value_counts())
            print(df["label_category"].value_counts())

print("\nAll downloads completed!")
