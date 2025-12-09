import torch
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import esm

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "ec_data_cleaned.csv"
EMB_DIR = ROOT / "data" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

print("读取清洗后的数据:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

sequences = df["Sequence"].tolist()
ids = df["ID"].tolist()
N = len(sequences)
print("数据量:", N)

print("加载 ESM-2 t33_650M 模型...")
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)

batch_converter = alphabet.get_batch_converter()

# 一条一条来（MPS 下最稳定）
BATCH_SIZE = 1

embedding_dim = 1280
output_path = EMB_DIR / "ec_esm2_embeddings.npy"

# 预分配数组（节省内存 & 避免 append）
all_embeddings = np.zeros((N, embedding_dim), dtype=np.float32)

print("开始提取 embedding（可能需要 10 分钟）...")

idx = 0
for seq_id, seq in tqdm(zip(ids, sequences), total=N):
    batch = [(seq_id, seq)]
    _, _, tokens = batch_converter(batch)
    tokens = tokens.to(device)

    with torch.no_grad():
        out = model(tokens, repr_layers=[model.num_layers], return_contacts=False)
        reps = out["representations"][model.num_layers]  # (1, L, 1280)

    emb = reps.mean(dim=1).cpu().numpy()[0]  # 取出 (1280,)
    all_embeddings[idx] = emb
    idx += 1

# 保存
np.save(output_path, all_embeddings)
print("保存成功:", output_path)
print("最终 embedding 形状:", all_embeddings.shape)
