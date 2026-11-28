"""Train the ingredient classifier and evaluate on unseen canonical ingredients."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from kb import CONCERNS
from model import IngredientNet, encode

SEED = 0
EPOCHS = 15
BATCH_SIZE = 256
SAMPLES_PER_INGREDIENT = 32
ROOT = Path(__file__).resolve().parent
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))

df = pd.read_csv(ROOT / "dataset.csv")
required = {"ingredient_text", "canonical_name", "risk_level", *CONCERNS}
missing_columns = required - set(df.columns)
if missing_columns:
    raise ValueError(f"dataset.csv is missing columns: {sorted(missing_columns)}")
if df["risk_level"].isna().any() or df["canonical_name"].isna().any():
    raise ValueError("dataset.csv has missing target labels or canonical names")

missing_text = df["ingredient_text"].isna() | df["ingredient_text"].astype(str).str.strip().eq("")
print(f"Rows with missing/blank ingredient text: {int(missing_text.sum())}; excluded from training.")
df = df.loc[~missing_text].reset_index(drop=True)
df["risk_level"] = df["risk_level"].astype(int)
if not df["risk_level"].isin(range(4)).all():
    raise ValueError("risk_level must contain integer classes 0 through 3")

# Keep every spelling variant of a canonical ingredient in the same split.
groups = df["canonical_name"].to_numpy()
targets = df["risk_level"].to_numpy()
trainval_idx, test_idx = next(
    StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
        np.zeros(len(df)), targets, groups
    )
)
train_rel, val_rel = next(
    StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1).split(
        np.zeros(len(trainval_idx)),
        targets[trainval_idx],
        groups[trainval_idx],
    )
)
train_idx, val_idx = trainval_idx[train_rel], trainval_idx[val_rel]
split_groups = [set(groups[ix]) for ix in (train_idx, val_idx, test_idx)]
if (split_groups[0] & split_groups[1]) or (split_groups[0] & split_groups[2]) or (split_groups[1] & split_groups[2]):
    raise RuntimeError("Canonical ingredient leakage detected between data splits")


def sample_per_ingredient(indices, seed):
    rng = np.random.default_rng(seed)
    sampled = []
    for ingredient in np.unique(groups[indices]):
        ingredient_idx = indices[groups[indices] == ingredient]
        sampled.extend(
            rng.choice(ingredient_idx, min(SAMPLES_PER_INGREDIENT, len(ingredient_idx)), replace=False)
        )
    rng.shuffle(sampled)
    return np.asarray(sampled, dtype=int)


train_source_rows = len(train_idx)
val_source_rows = len(val_idx)
test_source_rows = len(test_idx)
train_idx = sample_per_ingredient(train_idx, SEED)
val_idx = sample_per_ingredient(val_idx, SEED + 2)
test_idx = sample_per_ingredient(test_idx, SEED + 3)
X = torch.tensor([encode(text) for text in df["ingredient_text"].astype(str)], dtype=torch.long)
yr = torch.tensor(targets, dtype=torch.long)
yc = torch.tensor(df[CONCERNS].to_numpy(dtype=np.float32), dtype=torch.float32)
device = "cuda" if torch.cuda.is_available() else "cpu"
net = IngredientNet().to(device)
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
steps_per_epoch = (len(train_idx) + BATCH_SIZE - 1) // BATCH_SIZE
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, 4e-3, total_steps=EPOCHS * steps_per_epoch
)
risk_loss = nn.CrossEntropyLoss()
concern_loss = nn.BCEWithLogitsLoss()


def evaluate(indices):
    net.eval()
    risk_outputs, concern_outputs = [], []
    with torch.no_grad():
        for start in range(0, len(indices), BATCH_SIZE):
            batch = indices[start:start + BATCH_SIZE]
            risk_logits, concern_logits = net(X[batch].to(device))
            risk_outputs.append(risk_logits.cpu())
            concern_outputs.append(concern_logits.cpu())
    risk_pred = torch.cat(risk_outputs).argmax(1).numpy()
    concern_pred = (torch.sigmoid(torch.cat(concern_outputs)) >= 0.5).int().numpy()
    risk_true = yr[indices].numpy()
    concern_true = yc[indices].int().numpy()
    return {
        "risk_accuracy": float(accuracy_score(risk_true, risk_pred)),
        "risk_macro_f1": float(f1_score(risk_true, risk_pred, average="macro", zero_division=0)),
        "concern_micro_f1": float(f1_score(concern_true, concern_pred, average="micro", zero_division=0)),
        "concern_macro_f1": float(f1_score(concern_true, concern_pred, average="macro", zero_division=0)),
        "risk_confusion_matrix": confusion_matrix(risk_true, risk_pred, labels=[0, 1, 2, 3]).tolist(),
    }


best_score = -1.0
model_path = ROOT / "model.pt"
for epoch in range(EPOCHS):
    net.train()
    permutation = np.random.permutation(train_idx)
    total_loss = 0.0
    for start in range(0, len(permutation), BATCH_SIZE):
        batch = permutation[start:start + BATCH_SIZE]
        risk_logits, concern_logits = net(X[batch].to(device))
        loss = risk_loss(risk_logits, yr[batch].to(device)) + concern_loss(
            concern_logits, yc[batch].to(device)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(batch)

    validation = evaluate(val_idx)
    selection_score = validation["risk_macro_f1"] + validation["concern_macro_f1"]
    print(
        f"epoch {epoch + 1:02d} loss {total_loss / len(train_idx):.4f} "
        f"val risk-accuracy {validation['risk_accuracy']:.3f} "
        f"risk-macro-F1 {validation['risk_macro_f1']:.3f} "
        f"concern-macro-F1 {validation['concern_macro_f1']:.3f}"
    )
    if selection_score > best_score:
        best_score = selection_score
        torch.save(net.state_dict(), model_path)

net.load_state_dict(torch.load(model_path, map_location=device))
test_metrics = evaluate(test_idx)
metrics = {
    "model": "IngredientNet (character CNN + residual blocks + BiLSTM + attention)",
    "device": device,
    "seed": SEED,
    "epochs": EPOCHS,
    "dataset_rows": int(len(df)),
    "excluded_missing_text_rows": int(missing_text.sum()),
    "split": {
        name: {
            "rows": int(len(indices)),
            "source_rows": int(source_rows),
            "canonical_ingredients": int(len(split_groups[position])),
        }
        for position, (name, indices, source_rows) in enumerate(
            (
                ("train", train_idx, train_source_rows),
                ("validation", val_idx, val_source_rows),
                ("test", test_idx, test_source_rows),
            )
        )
    },
    "sampled_rows_per_ingredient": SAMPLES_PER_INGREDIENT,
    "test": test_metrics,
    "label_provenance": "Synthetic labels generated from the illustrative knowledge base in kb.py; not clinically validated.",
}
with (ROOT / "metrics.json").open("w", encoding="utf-8") as output:
    json.dump(metrics, output, indent=2)
print(
    "Held-out canonical-ingredient test: "
    f"risk accuracy {test_metrics['risk_accuracy']:.3f}, "
    f"risk macro-F1 {test_metrics['risk_macro_f1']:.3f}, "
    f"concern micro-F1 {test_metrics['concern_micro_f1']:.3f}, "
    f"concern macro-F1 {test_metrics['concern_macro_f1']:.3f}"
)
