import os
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.classifier_guided import Classifier
from protgen.models.transformer import Transformer

NUM_EPOCHS = 50
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
NUM_HIDDEN = 128
SEED = 67

CKPT_PATH = "./src/protgen/models/classifier.pt"
RESULTS_DIR = "results/classifier"

torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)
print(f"Training on: {device}")

train_data = ProteinDataset(path_to_data="./data/train.csv")
val_data = ProteinDataset(path_to_data="./data/val.csv")
test_data = ProteinDataset(path_to_data="./data/test.csv")

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

MAX_LENGTH = train_data.max_length
positions = torch.arange(MAX_LENGTH, device=device)

best_transformer = torch.load(
    "./src/protgen/models/transformer_drp02_block5.pt",
    weights_only=True,
    map_location=device,
)

transformer = Transformer(
    vocab_size=train_data.vocab_size,
    dim_embedding=best_transformer["dim_embedding"],
    num_hidden=best_transformer["hidden_units"],
    dim_head=best_transformer["head_dim"],
    dropout=best_transformer["dropout"],
    max_seq_len=MAX_LENGTH,
    num_blocks=best_transformer["blocks"],
)
transformer.load_state_dict(best_transformer["weights"])

classifier = Classifier(
    transformer,
    num_features=best_transformer["dim_embedding"],
    num_hidden=NUM_HIDDEN,
).to(device)

trainable = [p for p in classifier.parameters() if p.requires_grad]
optimizer = optim.Adam(trainable, lr=LEARNING_RATE)
print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")


def make_prefixes(x, length, generator=None):
    full_len = length + 2
    draw = torch.rand(x.size(0), device=x.device, generator=generator)
    cut = (draw * full_len).long() + 1
    return x.masked_fill(positions[None, :] >= cut[:, None], 0), cut


def accuracy(logits, y):
    return float((logits.argmax(dim=1) == y).sum().item())


@torch.no_grad()
def evaluate(loader, generator=None, clean=False):
    classifier.eval()
    total_loss, total_correct, num_examples = 0.0, 0.0, 0
    for x, _, y, length in loader:
        x, y, length = x.to(device), y.to(device), length.to(device)
        if clean:
            x_in, cut = x, length + 2
        else:
            x_in, cut = make_prefixes(x, length, generator=generator)
        logits = classifier(x_in, lengths=cut)
        total_loss += F.cross_entropy(logits, y).item() * x.size(0)
        total_correct += accuracy(logits, y)
        num_examples += x.size(0)
    return total_loss / num_examples, total_correct / num_examples


val_generator = torch.Generator(device=device)

train_losses, val_losses, train_accs, val_accs = [], [], [], []
best_val_loss, best_epoch = float("inf"), 0

print(f"Training the classification head for {NUM_EPOCHS} epochs ...")
for e in range(NUM_EPOCHS):

    classifier.train()
    epoch_loss, epoch_correct, num_examples = 0.0, 0.0, 0

    for x, _, y, length in train_loader:
        x, y, length = x.to(device), y.to(device), length.to(device)
        x_prefix, cut = make_prefixes(x, length)

        optimizer.zero_grad()
        logits = classifier(x_prefix, lengths=cut)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * x.size(0)
        epoch_correct += accuracy(logits, y)
        num_examples += x.size(0)

    train_losses.append(epoch_loss / num_examples)
    train_accs.append(epoch_correct / num_examples)

    val_generator.manual_seed(SEED)
    val_loss, val_acc = evaluate(val_loader, generator=val_generator)
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    marker = ""
    if val_loss < best_val_loss:
        best_val_loss, best_epoch = val_loss, e + 1
        torch.save(
            {
                "weights": classifier.state_dict(),
                "num_features": best_transformer["dim_embedding"],
                "num_hidden": NUM_HIDDEN,
                "vocab_size": train_data.vocab_size,
                "max_seq_len": MAX_LENGTH,
                "epoch": best_epoch,
                "val_loss": best_val_loss,
                "val_acc": val_acc,
            },
            CKPT_PATH,
        )
        marker = "   <- best, saved"

    print(
        "Epoch %2i   Train Cost: %0.3f   Train Acc: %0.3f   Val Cost: %0.3f   Val Acc: %0.3f%s"
        % (e + 1, train_losses[-1], train_accs[-1], val_loss, val_acc, marker)
    )

print(f"\nBest validation loss: {best_val_loss:.3f} at epoch {best_epoch}")

ckpt = torch.load(CKPT_PATH, weights_only=True, map_location=device)
classifier.load_state_dict(ckpt["weights"])

test_generator = torch.Generator(device=device)
test_generator.manual_seed(SEED)
test_loss_partial, test_acc_partial = evaluate(test_loader, generator=test_generator)
test_loss_clean, test_acc_clean = evaluate(test_loader, clean=True)

summary = (
    f"Classifier head on frozen transformer_best.pt\n"
    f"  best epoch              : {best_epoch} of {NUM_EPOCHS}\n"
    f"  val loss / acc          : {best_val_loss:.3f} / {ckpt['val_acc']:.3f}\n"
    f"  test loss / acc (clean) : {test_loss_clean:.3f} / {test_acc_clean:.3f}\n"
    f"  test loss / acc (prefix): {test_loss_partial:.3f} / {test_acc_partial:.3f}\n"
)
print()
print(summary)

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(f"{RESULTS_DIR}/results_test_classifier.txt", "w") as f:
    f.write(summary)
