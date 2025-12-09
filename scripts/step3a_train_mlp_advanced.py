import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    average_precision_score,
)
from pathlib import Path
from tqdm import tqdm

# =======================================================
# 路径
# =======================================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
EMB_DIR = DATA_DIR / "embeddings"
SPLIT_DIR = DATA_DIR / "splits"

# =======================================================
# 1. 加载 ESM2 embedding
# =======================================================
X_train = np.load(EMB_DIR / "esm2_train_embeddings.npy")
X_val   = np.load(EMB_DIR / "esm2_val_embeddings.npy")
X_test  = np.load(EMB_DIR / "esm2_test_embeddings.npy")

print("Train:", X_train.shape)
print("Val:  ", X_val.shape)
print("Test: ", X_test.shape)

# =======================================================
# 2. 加载 Level-3 多标签
# =======================================================
df_clean = pd.read_csv(PROC_DIR / "ec_data_cleaned_level3.csv")
df_clean["EC_list"] = df_clean["EC_list_str"].apply(lambda x: x.split(";"))

label_map = pd.read_csv(PROC_DIR / "ec_label_map_level3.tsv", sep="\t")
ec2idx = {ec: i for i, ec in enumerate(label_map["EC"])}
num_classes = len(ec2idx)
print("标签数（Level-3）:", num_classes)

# 读取 train/val/test ID 顺序，使 embedding 对齐
train_ids = [line.strip() for line in open(SPLIT_DIR / "ids_train_family_v1.txt")]
val_ids   = [line.strip() for line in open(SPLIT_DIR / "ids_val_family_v1.txt")]
test_ids  = [line.strip() for line in open(SPLIT_DIR / "ids_test_family_v1.txt")]

df_clean = df_clean.set_index("ID")

def build_multilabel(ids):
    labels = np.zeros((len(ids), num_classes), dtype=np.float32)
    for i, pid in enumerate(ids):
        ecs = df_clean.loc[pid, "EC_list"]
        for ec in ecs:
            labels[i, ec2idx[ec]] = 1.0
    return labels

y_train = build_multilabel(train_ids)
y_val   = build_multilabel(val_ids)
y_test  = build_multilabel(test_ids)

print("y_train:", y_train.shape)

# 转 tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val   = torch.tensor(X_val, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32)
y_val   = torch.tensor(y_val, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=32)
test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=32)

# =======================================================
# 3. 定义 MLP（多标签输出）
# =======================================================
class MLP(nn.Module):
    def __init__(self, input_dim=1280, hidden_dim=512, dropout=0.2, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

model = MLP(input_dim=X_train.shape[1], hidden_dim=512, dropout=0.3, num_classes=num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print("使用设备:", device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
epochs = 50
patience = 6

best_val_macro_f1 = 0.0
patience_counter = 0

# =======================================================
# 4. 多标签评估函数
# =======================================================
def eval_model(loader, allowed_labels=None):
    """
    allowed_labels: 只评估train中出现过的label（避免test-only标签拖垮指标）
    """
    model.eval()
    logits_list = []
    true_list = []

    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            logits = model(Xb)
            logits_list.append(logits.cpu().numpy())
            true_list.append(yb.numpy())

    logits = np.concatenate(logits_list)
    y_true = np.concatenate(true_list)

    probs = 1 / (1 + np.exp(-logits))   # sigmoid
    preds = (probs >= 0.5).astype(int)

    # 如果需要过滤 test-only label
    if allowed_labels is not None:
        y_true = y_true[:, allowed_labels]
        preds  = preds[:, allowed_labels]
        probs  = probs[:, allowed_labels]

    f1_micro = f1_score(y_true, preds, average="micro", zero_division=0)
    f1_macro = f1_score(y_true, preds, average="macro", zero_division=0)

    try:
        aupr_micro = average_precision_score(y_true, probs, average="micro")
        aupr_macro = average_precision_score(y_true, probs, average="macro")
    except:
        aupr_micro, aupr_macro = 0.0, 0.0

    return {
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "aupr_micro": aupr_micro,
        "aupr_macro": aupr_macro,
    }


# =======================================================
# 5. 训练循环（基于 macro-F1 early stopping）
# =======================================================
for epoch in range(epochs):
    model.train()
    losses = []

    for Xb, yb in train_loader:
        Xb = Xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        logits = model(Xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    val_metrics = eval_model(val_loader)

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Train Loss: {np.mean(losses):.4f} | "
        f"Val F1 micro/macro: {val_metrics['f1_micro']:.4f}/{val_metrics['f1_macro']:.4f} | "
        f"Val AUPR micro/macro: {val_metrics['aupr_micro']:.4f}/{val_metrics['aupr_macro']:.4f}"
    )

    if val_metrics["f1_macro"] > best_val_macro_f1:
        best_val_macro_f1 = val_metrics["f1_macro"]
        patience_counter = 0
        torch.save(model.state_dict(), ROOT / "best_mlp_advanced.pt")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping 触发")
            break
# 获取train中实际出现过的标签
train_label_sum = y_train.sum(axis=0)
allowed_labels = np.where(train_label_sum > 0)[0]

print("可预测标签数:", len(allowed_labels))

# =======================================================
# 6. 测试集评估
# =======================================================
model.load_state_dict(torch.load(ROOT / "best_mlp_advanced.pt", map_location=device))
val_metrics = eval_model(val_loader, allowed_labels=allowed_labels)
test_metrics = eval_model(test_loader, allowed_labels=allowed_labels)

#test_metrics = eval_model(test_loader)

print("\n============== 测试结果（MLP advanced Multi-Label） ==============")
print(f"Test F1 micro/macro: {test_metrics['f1_micro']:.4f} / {test_metrics['f1_macro']:.4f}")
print(f"Test AUPR micro/macro: {test_metrics['aupr_micro']:.4f} / {test_metrics['aupr_macro']:.4f}")
print("======================================================")
