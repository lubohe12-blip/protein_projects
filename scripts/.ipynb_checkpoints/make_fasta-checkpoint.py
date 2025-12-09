import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data_path = root / "data" / "processed" / "ec_data_cleaned.csv"
out_fasta = root / "clustering" / "ec_sequences.fasta"

df = pd.read_csv(data_path)

with open(out_fasta, "w") as f:
    for _, row in df.iterrows():
        f.write(f">{row['ID']}\n{row['Sequence']}\n")

print("FASTA 写到:", out_fasta)
