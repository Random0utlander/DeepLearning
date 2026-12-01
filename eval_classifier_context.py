import os

import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset, FAMILIES
from protgen.models.transformer import Transformer
from protgen.models.classifier_guided import Classifier

FRACTIONS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
BATCH_SIZE = 512
RESULTS_DIR = "results/classifier"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_data = ProteinDataset(path_to_data="./data/test.csv")
loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
MAX_LENGTH = test_data.max_length
positions = torch.arange(MAX_LENGTH, device=device)

best_transformer = torch.load(
    "./src/protgen/models/transformer_drp02_block5.pt", weights_only=True, map_location=device
)
best_classifier = torch.load(
    "./src/protgen/models/classifier.pt", weights_only=True, map_location=device
)

transformer = Transformer(
    vocab_size=test_data.vocab_size,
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

rows = []
print(f"Scoring {len(test_data)} test sequences on {device}")
print(f"{'fraction':>9}  {'tokens':>7}  {'overall':>8}  " + "  ".join(f"{f:>7}" for f in FAMILIES))

with torch.no_grad():
    for fraction in FRACTIONS:
        n_correct, n_total, token_sum = 0, 0, 0
        per_family_correct = torch.zeros(len(FAMILIES))
        per_family_total = torch.zeros(len(FAMILIES))

        for x, _, y, length in loader:
            x, y, length = x.to(device), y.to(device), length.to(device)
            full_len = length + 2
            cut = (full_len.float() * fraction).round().long().clamp(min=1, max=MAX_LENGTH)
            x_prefix = x.masked_fill(positions[None, :] >= cut[:, None], 0)

            hit = (classifier(x_prefix, lengths=cut).argmax(dim=1) == y)
            n_correct += hit.sum().item()
            n_total += y.numel()
            token_sum += cut.sum().item()

            for f in range(len(FAMILIES)):
                in_family = y == f
                per_family_correct[f] += hit[in_family].sum().item()
                per_family_total[f] += in_family.sum().item()

        row = {
            "fraction": fraction,
            "mean_prefix_tokens": token_sum / n_total,
            "accuracy": n_correct / n_total,
        }
        for f, name in enumerate(FAMILIES):
            row[name] = (per_family_correct[f] / per_family_total[f]).item()
        rows.append(row)

        print(
            f"{fraction:>9.2f}  {row['mean_prefix_tokens']:>7.1f}  {row['accuracy']:>8.3f}  "
            + "  ".join(f"{row[f]:>7.3f}" for f in FAMILIES)
        )

os.makedirs(RESULTS_DIR, exist_ok=True)
frame = pd.DataFrame(rows)
frame.to_csv(f"{RESULTS_DIR}/accuracy_vs_context.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(frame["fraction"], frame["accuracy"], "o-", color="black", linewidth=2, label="overall")
for name in FAMILIES:
    ax.plot(frame["fraction"], frame[name], "o--", linewidth=1, markersize=4, label=name)
ax.axhline(1 / len(FAMILIES), color="grey", linestyle=":", label="chance")
ax.set_xlabel("fraction of sequence observed")
ax.set_ylabel("test accuracy")
ax.set_title("Family prediction vs. observed context")
ax.set_ylim(0, 1.02)
ax.legend()
fig.tight_layout()
fig.savefig(f"{RESULTS_DIR}/accuracy_vs_context.png", dpi=150)

print(f"\nWrote {RESULTS_DIR}/accuracy_vs_context.csv and .png")
