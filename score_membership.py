import glob
import os
import sys

import torch
import pandas as pd

from protgen.data import AA, FAMILIES, special_tokens
from protgen.models.transformer import Transformer
from protgen.models.classifier_guided import Classifier

MAX_LENGTH = 129
MAX_RESIDUES = MAX_LENGTH - 2
BATCH_SIZE = 256
RESULTS_DIR = "results/classifier"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = dict(zip(list(special_tokens) + list(AA), range(len(special_tokens) + len(AA))))

best_transformer = torch.load(
    "./src/protgen/models/transformer_drp02_block5.pt", weights_only=True, map_location=device
)
best_classifier = torch.load(
    "./src/protgen/models/classifier.pt", weights_only=True, map_location=device
)

transformer = Transformer(
    vocab_size=len(VOCAB),
    dim_embedding=best_transformer["dim_embedding"],
    num_hidden=best_transformer["hidden_units"],
    dim_head=best_transformer["head_dim"],
    dropout=best_transformer["dropout"],
    max_seq_len=MAX_LENGTH,
    num_blocks=best_transformer["blocks"],
)
transformer.load_state_dict(best_transformer["weights"])

classifier = Classifier(
    backbone=transformer,
    num_features=best_classifier["num_features"],
    num_hidden=best_classifier["num_hidden"],
)
classifier.load_state_dict(best_classifier["weights"])
classifier.to(device).eval()


def encode(sequence):
    residues = [r for r in sequence if r in VOCAB][:MAX_RESIDUES]
    x = torch.zeros(MAX_LENGTH, dtype=torch.long)
    x[0] = VOCAB["<BOS>"]
    for j, residue in enumerate(residues):
        x[j + 1] = VOCAB[residue]
    x[len(residues) + 1] = VOCAB["<EOS>"]
    return x, len(residues) + 2


@torch.no_grad()
def predict(sequences):
    probabilities = []
    for start in range(0, len(sequences), BATCH_SIZE):
        batch = sequences[start : start + BATCH_SIZE]
        encoded = [encode(s) for s in batch]
        x = torch.stack([e[0] for e in encoded]).to(device)
        lengths = torch.tensor([e[1] for e in encoded], device=device)
        probabilities.append(torch.softmax(classifier(x, lengths=lengths), dim=-1).cpu())
    return torch.cat(probabilities)


paths = sys.argv[1:] or sorted(glob.glob("results/sequences/*.csv"))
if not paths:
    sys.exit("No sample CSVs found in results/sequences/")

rows = []
header = f"{'file':<44} {'n':>5} {'len':>6} {'empty':>6}  " + "  ".join(f"{f:>7}" for f in FAMILIES)
print(f"Scoring {len(paths)} sample set(s) on {device}\n")
print(header)
print("-" * len(header))

for path in paths:
    frame = pd.read_csv(path)
    if "sequence" not in frame.columns:
        print(f"{os.path.basename(path):<44} no `sequence` column, skipped")
        continue

    sequences = [str(s) for s in frame["sequence"].fillna("")]
    if not sequences:
        print(f"{os.path.basename(path):<44} empty file, skipped")
        continue

    probabilities = predict(sequences)
    predictions = probabilities.argmax(dim=1)
    lengths = [len(s) for s in sequences]

    row = {
        "file": os.path.basename(path),
        "n": len(sequences),
        "mean_length": sum(lengths) / len(lengths),
        "empty_fraction": sum(1 for n in lengths if n == 0) / len(lengths),
    }
    for f, name in enumerate(FAMILIES):
        row[f"predicted_{name}"] = (predictions == f).float().mean().item()
        row[f"mean_p_{name}"] = probabilities[:, f].mean().item()
    rows.append(row)

    print(
        f"{row['file']:<44} {row['n']:>5} {row['mean_length']:>6.1f} {row['empty_fraction']:>6.2f}  "
        + "  ".join(f"{row['predicted_' + f]:>7.3f}" for f in FAMILIES)
    )

if rows:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = f"{RESULTS_DIR}/membership.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")
