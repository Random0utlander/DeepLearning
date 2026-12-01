import os

import torch
import pandas as pd

from protgen.models.transformer import Transformer
from protgen.models.classifier_guided import Classifier
from protgen.data import AA, FAMILIES, special_tokens

BATCH_SIZE = 100
MAX_LENGTH = 129
LAMBDAS = [0, 1, 2, 4]
FAM = 0
CAND_CHUNK = 4
SEED = 67
OUT_DIR = "./results/sequences"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_SIZE = len(special_tokens) + len(AA)
CANDIDATES = list(range(2, VOCAB_SIZE))

best_transformer = torch.load(
    "./src/protgen/models/transformer_best.pt", weights_only=True, map_location=device
)
best_classifier = torch.load(
    "./src/protgen/models/classifier.pt", weights_only=True, map_location=device
)

transformer = Transformer(
    vocab_size=VOCAB_SIZE,
    dim_embedding=best_transformer["dim_embedding"],
    num_hidden=best_transformer["hidden_units"],
    dim_head=best_transformer["head_dim"],
    dropout=best_transformer["dropout"],
    max_seq_len=MAX_LENGTH,
    num_blocks=best_transformer["blocks"]
).to(device)

transformer.load_state_dict(best_transformer["weights"])

classifier = Classifier(
    backbone=transformer,
    num_features=best_classifier["num_features"],
    num_hidden=best_classifier["num_hidden"],
)
classifier.load_state_dict(best_classifier["weights"])

classifier.to(device).eval()
transformer.eval()
classifier.eval()


def decode(tokens):
    total_tokens = list(special_tokens) + list(AA)
    vocab = dict(zip(total_tokens, range(len(total_tokens))))
    idx_to_vocab = {index: token for token, index in vocab.items()}
    residues = set(AA)
    return "".join(
        idx_to_vocab[int(token)]
        for token in tokens
        if idx_to_vocab.get(int(token)) in residues
    )


def guidance_scores(prefix, i):
    scores = torch.zeros(BATCH_SIZE, VOCAB_SIZE, device=device)
    for start in range(0, len(CANDIDATES), CAND_CHUNK):
        chunk = CANDIDATES[start : start + CAND_CHUNK]
        n = len(chunk)
        batch = prefix.unsqueeze(0).repeat(n, 1, 1)
        batch[:, :, i] = torch.tensor(chunk, device=device)[:, None]
        batch = batch.reshape(n * BATCH_SIZE, i + 1)
        lengths = torch.full(
            (n * BATCH_SIZE,), i + 1, device=device, dtype=torch.long
        )
        logits = classifier(batch, lengths=lengths)
        log_fam = torch.log_softmax(logits, dim=-1)[:, FAM].view(n, BATCH_SIZE)
        scores[:, chunk] = log_fam.t()
    return scores


os.makedirs(OUT_DIR, exist_ok=True)
print(f"Guiding towards family {FAM} ({FAMILIES[FAM]}) on {device}")

for Lambda in LAMBDAS:
    torch.manual_seed(SEED)
    tokens = torch.zeros(BATCH_SIZE, MAX_LENGTH, dtype=torch.long, device=device)
    tokens[:, 0] = 1

    with torch.no_grad():
        for i in range(1, MAX_LENGTH):
            log_lm = torch.log_softmax(transformer(tokens[:, :i])[:, -1, :], dim=-1)

            if Lambda == 0:
                log_guided = log_lm
            else:
                log_guided = log_lm + Lambda * guidance_scores(tokens[:, : i + 1], i)

            log_guided[:, :2] = -float("inf")
            probabilities = torch.softmax(log_guided, dim=-1)
            tokens[:, i] = torch.multinomial(probabilities, num_samples=1).squeeze(1)

    is_eos = (tokens == 2).long()
    after_eos = (is_eos.cumsum(dim=1) - is_eos) > 0
    output = tokens.masked_fill(after_eos, 0)

    sequences = [decode(seq) for seq in output.cpu()]
    path = f"{OUT_DIR}/classifier_guided_fam{FAM}_lambda{Lambda}.csv"
    pd.DataFrame(sequences, columns=["sequence"]).to_csv(path, index=False)

    mean_length = sum(len(s) for s in sequences) / len(sequences)
    print(f"lambda={Lambda}: {len(sequences)} sequences, mean length {mean_length:.1f} -> {path}")
