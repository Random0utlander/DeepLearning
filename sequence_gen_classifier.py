import torch
from protgen.models.transformer import Transformer
from protgen.models.classifier_guided import Classifier
from protgen.data import ProteinDataset
from protgen.data.make_tokens import TokenDataset
from torch.utils.data import DataLoader
from protgen.data import AA, FAMILIES, IGNORE_INDEX, special_tokens
import matplotlib.pyplot as plt
import pandas as pd

val_data = ProteinDataset(path_to_data="./data/val.csv")
val_loader = DataLoader(val_data, batch_size=32)
BATCH_SIZE = 200
MAX_LENGTH = 129
lambdas = [0, 1, 2, 3, 4]  # Strength of Guidance (0 = Pure Transformer Generation)
N_LAMBDAS = len(lambdas)
FAMS = [0, 1, 2]


SEED = 67
torch.manual_seed(SEED)

VOCAB_SIZE = len(special_tokens) + len(AA)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")

# Load the best Transformer model. The checkpoints were saved on a GPU, so map_location
# is needed to load them on a CPU-only machine.
best_transformer = torch.load(
    "./src/protgen/models/transformer_drp02_block5.pt",
    weights_only=True,
    map_location=device,
)

# Load the best Classifier model
best_classifier = torch.load(
    "./src/protgen/models/classifier.pt", weights_only=True, map_location=device
)

# Create the Transformer model
transformer = Transformer(
    vocab_size=VOCAB_SIZE,
    dim_embedding=best_transformer["dim_embedding"],
    num_hidden=best_transformer["hidden_units"],
    dim_head=best_transformer["head_dim"],
    dropout=best_transformer["dropout"],
    max_seq_len=MAX_LENGTH,
    num_blocks=best_transformer["blocks"],
).to(device)

# Load the weights of the best model into the Transformer instance
transformer.load_state_dict(best_transformer["weights"])

# Create the classifier
classifier = Classifier(
    backbone=transformer,
    num_features=best_transformer["dim_embedding"],
    num_hidden=128,
).to(device)

classifier.load_state_dict(best_classifier["weights"])

# set the model to evaluation mode
transformer.eval()
classifier.eval()

for FAM in FAMS:
    print("generating for family :", FAM)

    inputs = torch.zeros(N_LAMBDAS*BATCH_SIZE, MAX_LENGTH, dtype=int, device=device)
    inputs[:, 0] = 1

    # One lambda value per generated sequence
    lambda_tensor = torch.tensor(
        lambdas,
        dtype=torch.float32,
        device=device
    ).repeat_interleave(BATCH_SIZE).unsqueeze(1)


    log_classifier = torch.zeros(N_LAMBDAS*BATCH_SIZE, VOCAB_SIZE, device=device)

    with torch.no_grad():
        for i in range(1, MAX_LENGTH):  # index runs from 1 to 128 inclusive
            output_transformer = transformer(inputs)  # Re-feed next column

            # starts at 2 so that <EOS> is scored by the classifier like any other
            # candidate; leaving it out gives <EOS> a free 0.0 that lambda then favours
            for id_amino in range(2,len(AA)+3,1):
                classifier_input = inputs.clone()
                classifier_input[:,i]= id_amino # Old sequence + current Amino acid
                logits_next_AA = classifier(classifier_input) # Batch_Size * len(FAMILIES) Probabilities family of current Amino acid string iteration
                log_next_AA = torch.log_softmax(logits_next_AA, dim=-1)
                log_classifier[:,id_amino] = log_next_AA[:,FAM] # Selection of guidence family

            logits_transformer = output_transformer[:, i - 1, :] # Slice at current token prediction (-1 because we dont count the <BOS> column)
            # Combine probabilites of next token with probabilites of Amino beeing of FAM
            log_transformer = torch.log_softmax(logits_transformer, dim=-1)

            logits_guided = log_transformer + lambda_tensor * log_classifier
            logits_guided[:, :2] = -float("inf")

            probabilities = torch.softmax(
                logits_guided, dim=1
            )  # Logits -> Probabilities

            inputs[:, i] = torch.multinomial(probabilities, num_samples=1).squeeze(
                1
            )  # Sample Column along all sequences and update input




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


    for idx, lam in enumerate(lambdas):

        start = idx * BATCH_SIZE
        end = (idx + 1) * BATCH_SIZE

        output = inputs[start:end].clone()

        # Mask all the positions in front of the first <EOS> (2)
        is_two = (output == 2).long()

        after_two = (is_two.cumsum(dim=1) - is_two) > 0

        output = output.masked_fill(after_two, 0)

        sequences = [decode(seq) for seq in output]

        pd.DataFrame(
            sequences,
            columns=["sequence"]
        ).to_csv(
            f"./results/sequences/guided_generated_sequences_fam{FAM}_lambda{lam}.csv",
            index=False
        )

        print(f"Finished lambda = {lam}")
