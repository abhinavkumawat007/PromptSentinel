import pandas as pd

df = pd.read_csv("data/raw/hlyn_dataset.csv")

for label, name in [(0, "BENIGN"), (1, "MALICIOUS")]:
    print(f"\n{'='*60}")
    print(f"{name} EXAMPLES")
    print(f"{'='*60}")

    samples = df[df["label"] == label].sample(
        n=20,
        random_state=42
    )

    for i, row in enumerate(samples["text"], 1):
        print(f"\n{i}. {str(row)[:500]}")