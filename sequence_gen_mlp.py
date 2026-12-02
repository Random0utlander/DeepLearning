import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (e.g. on the HPC); figures are saved to disk
import matplotlib.pyplot as plt
import pandas as pd
import torch

from protgen.data import AA, ProteinDataset, special_tokens
from protgen.models.mlp import MLP

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "src" / "protgen" / "models" / "mlp_best.pt"
TRAIN_CSV = ROOT / "data" / "train.csv"
SEQ_DIR = ROOT / "results" / "sequences"
PLOT_DIR = ROOT / "results" / "mlp"

# ----------------------------------------------------------------------
# Generation settings
# ----------------------------------------------------------------------
SEED = 42
NUM_SEQUENCES = 200

# 2*(max_length+padding) of the training sequences, so we can see if the
# model does not understand when to stop.
MAX_LENGTH = (127 + 2) * 2

PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
TRAIN_MIN, TRAIN_MAX = 68, 127


def decode(tokens):
    """Convert a tensor of token ids to a string of letters

    Only the 20 residues have a character: <BOS>, <EOS>, <PAD> and the IGNORE_INDEX of a
    shifted target are dropped, so decoding either x or x_shifted gives the protein back.
    """
    total_tokens = list(special_tokens) + list(AA)
    vocab = dict(zip(total_tokens, range(len(total_tokens))))
    idx_to_vocab = {index: token for token, index in vocab.items()}
    residues = set(AA)
    return "".join(
        idx_to_vocab[int(token)]
        for token in tokens
        if idx_to_vocab.get(int(token)) in residues
    )


def load_model():
    """Load the best trained MLP and put it in eval mode."""
    best_mlp = torch.load(MODEL_PATH, weights_only=True)

    # vocab size was not saved with the model, so we calculate it here
    vocab_size = len(special_tokens) + len(AA)

    mlp = MLP(
        vocab_size=vocab_size,
        dim_embedding=best_mlp["embedding_size"],
        num_hidden=best_mlp["hidden_units"],
        window_size=best_mlp["window_size"],
    )
    mlp.load_state_dict(best_mlp["weights"])
    mlp.eval()

    print(best_mlp["embedding_size"], best_mlp["hidden_units"], best_mlp["loss"])
    return mlp, best_mlp["window_size"]


def generate(mlp, window_size):
    """Sample NUM_SEQUENCES sequences in parallel, starting from [<PAD>, <PAD>, <BOS>]."""
    torch.manual_seed(SEED)  # For reproducibility

    # [<PAD>, ..., <PAD>, <BOS>] starting tokens
    input = torch.LongTensor([PAD_ID] * (window_size - 1) + [BOS_ID]).repeat(
        NUM_SEQUENCES, 1
    )

    # Track which sequences have reached EOS
    finished = torch.zeros(NUM_SEQUENCES, dtype=torch.bool)

    with torch.no_grad():
        for _ in range(MAX_LENGTH):

            # Context window (last `window_size` tokens of every sequence)
            context = input[:, -window_size:]

            # size() = [num_sequences, vocabulary_size]
            logits = mlp(context)

            # logits -> probabilities
            probabilities = torch.softmax(logits, dim=-1)

            # Sample the next token for each sequence
            sampled_tokens = torch.multinomial(probabilities, num_samples=1)

            # Replace predictions with padding for already finished sequences
            next_tokens = torch.where(
                finished.unsqueeze(1),  # condition
                torch.full_like(sampled_tokens, PAD_ID),  # if true: padding token
                sampled_tokens,  # if false: the sampled token
            )

            # Append the new tokens
            input = torch.cat((input, next_tokens), dim=1)

            # Update mask (including sequences that predicted EOS)
            finished |= next_tokens.squeeze(1).eq(EOS_ID)

            # Stop if every sequence has finished
            if finished.all():
                break

    print(f"Number of finished sequences before max length: {finished.sum()}")
    print(
        f"Percentage of finished sequences: {finished.sum() / NUM_SEQUENCES * 100:.2f}%"
    )
    print(f"Maximum length: {MAX_LENGTH}")

    print(f"Generated sequences:{input}")
    print(f"Generated sequences shape: {input.shape}")
    return input


def save_sequences(input):
    """Decode the generated tokens and write them to results/sequences."""
    sequences = [decode(seq) for seq in input]
    print(f"Decoded sequences: {sequences}")

    SEQ_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sequences, columns=["sequence"]).to_csv(
        SEQ_DIR / "generated_sequences_mlp.csv", index=False
    )
    return sequences


def length_stats(sequences):
    lengths = [len(seq) for seq in sequences]

    print(f"Average length: {sum(lengths) / len(lengths):.2f}")
    print(f"Minimum length: {min(lengths)}")
    print(f"Maximum length: {max(lengths)}")

    print(
        "Because the model sees only 3 tokens, it can’t know how long the sequence has become, "
        "so the chance of drawing EOS at each step is roughly the same wherever you are"
    )
    return lengths


def training_lengths():
    train_ds = ProteinDataset(path_to_data=str(TRAIN_CSV))

    train_lengths = []
    for item in train_ds:
        tokens = item[0]  # first element = the token sequence
        protein = decode(tokens)  # token ids -> string of amino acids
        train_lengths.append(len(protein))
    return train_lengths


def plot_lengths(lengths, train_lengths):
    # Same integer bins for both so they share the x-axis
    bins = range(0, max(max(lengths), max(train_lengths)) + 2)

    plt.figure(figsize=(9, 5))
    plt.hist(
        train_lengths,
        bins=bins,
        density=True,
        alpha=0.55,
        label=f"Training (n={len(train_lengths):,})",
    )
    plt.hist(
        lengths,
        bins=bins,
        density=True,
        alpha=0.55,
        label=f"Generated MLP (n={len(lengths)})",
    )
    plt.axvline(
        TRAIN_MIN,
        color="k",
        ls="--",
        lw=1,
        label=f"Training min/max ({TRAIN_MIN}, {TRAIN_MAX})",
    )
    plt.axvline(TRAIN_MAX, color="k", ls="--", lw=1)
    plt.xlabel("Sequence length (residues)")
    plt.ylabel("Density")
    plt.title("Sequence length: generated vs. training proteins")
    plt.legend()
    plt.tight_layout()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)  # git-ignored, keep a local copy
    plt.savefig(PLOT_DIR / "length_distribution.png", dpi=200, bbox_inches="tight")
    plt.close()


def range_report(lengths):
    n = len(lengths)
    too_short = sum(l < TRAIN_MIN for l in lengths)
    too_long = sum(l > TRAIN_MAX for l in lengths)

    print(f"Generated shorter than {TRAIN_MIN}:  {too_short}/{n} = {too_short / n:.1%}")
    print(f"Generated longer than {TRAIN_MAX}: {too_long}/{n} = {too_long / n:.1%}")
    print(f"Outside the training range: {(too_short + too_long) / n:.1%}")
    print(
        f"Hit max_length ({MAX_LENGTH}) without EOS: {sum(l == MAX_LENGTH for l in lengths)}"
    )


def main():
    mlp, window_size = load_model()
    tokens = generate(mlp, window_size)
    sequences = save_sequences(tokens)
    lengths = length_stats(sequences)

    train_lengths = training_lengths()
    print(
        f"Training:  n={len(train_lengths)}, min={min(train_lengths)}, "
        f"max={max(train_lengths)}, mean={sum(train_lengths) / len(train_lengths):.2f}"
    )
    print(
        f"Generated: n={len(lengths)}, min={min(lengths)}, "
        f"max={max(lengths)}, mean={sum(lengths) / len(lengths):.2f}"
    )

    plot_lengths(lengths, train_lengths)
    range_report(lengths)


if __name__ == "__main__":
    main()
