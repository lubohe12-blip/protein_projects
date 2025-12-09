import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_CACHE"] = "/root/.cache/huggingface"

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from transformers import AutoTokenizer, AutoModel

# =============================
# 路径设置
# =============================
ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
EMB_DIR = ROOT / "data" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PROC_DIR / "ec_data_cleaned_level3.csv")

# 加载 split 文件
train_ids = [x.strip() for x in open(SPLIT_DIR / "ids_train_family_v1.txt")]
val_ids   = [x.strip() for x in open(SPLIT_DIR / "ids_val_family_v1.txt")]
test_ids  = [x.strip() for x in open(SPLIT_DIR / "ids_test_family_v1.txt")]

df = df[["ID", "Sequence"]].set_index("ID")

print("Loaded sequences:")
print(" Train:", len(train_ids))
print(" Val:  ", len(val_ids))
print(" Test: ", len(test_ids))

# =============================
# 使用 HF-Mirror 加速模型下载
# =============================
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
print("Loading model via HF-Mirror:", MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True).to(device)
model.eval()

# =============================
# embedding 函数
# =============================
def embed_sequences(id_list, save_path, batch_size=4):
    print(f"\nEmbedding {len(id_list)} sequences → {save_path}")

    all_embeddings = []
    seqs = [df.loc[_id]["Sequence"] for _id in id_list]

    for i in tqdm(range(0, len(seqs), batch_size)):
        batch = seqs[i: i+batch_size]

        tokens = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(device)

        with torch.no_grad():
            output = model(**tokens)

        cls_emb = output.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(cls_emb)

    arr = np.concatenate(all_embeddings, axis=0)
    np.save(save_path, arr)
    print("Saved:", save_path, arr.shape)


# =============================
# 运行 embedding
# =============================
embed_sequences(train_ids, EMB_DIR / "esm2_train_embeddings.npy")
embed_sequences(val_ids,   EMB_DIR / "esm2_val_embeddings.npy")
embed_sequences(test_ids,  EMB_DIR / "esm2_test_embeddings.npy")

print("\n全部 embedding 完成！")
