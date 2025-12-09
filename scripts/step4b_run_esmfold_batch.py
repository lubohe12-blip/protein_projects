import os
from pathlib import Path
from typing import Dict, List

import torch
import pandas as pd
from tqdm import tqdm
import esm

# =======================================================
# 路径配置（适配你的项目结构）
# =======================================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
STRUCT_DIR = DATA_DIR / "structures" / "pdb"
SPLIT_DIR = DATA_DIR / "splits"

STRUCT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = PROC_DIR / "ec_data_cleaned_level3.csv"  # 你清洗后的 EC CSV


# =======================================================
# 加载 CSV：ID → 序列
# =======================================================
def load_id_to_seq(csv_path: Path) -> Dict[str, str]:
    df = pd.read_csv(csv_path)
    
    if "ID" not in df.columns or "Sequence" not in df.columns:
        raise KeyError("CSV 必须包含列 ['ID', 'Sequence']")
    
    return dict(zip(df["ID"].astype(str), df["Sequence"].astype(str)))


# =======================================================
# 加载 split
# =======================================================
def load_id_list(path: Path) -> List[str]:
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


# =======================================================
# 初始化 ESMFold 模型（使用已下载好的权重）
# =======================================================
def load_esmfold(device="cuda"):
    print("Loading ESMFold model...")
    model, alphabet = esm.pretrained.esmfold_v1()
    model = model.eval().to(device)

    for p in model.parameters():
        p.requires_grad_(False)

    return model


# =======================================================
# 推理 + 保存 PDB
# =======================================================
def predict_and_save_pdb(model, pid, seq, out_path, device="cuda"):
    with torch.no_grad():
        pdb = model.infer_pdb(seq)

    out_path.write_text(pdb)


# =======================================================
# 处理一个 split
# =======================================================
def process_split(split_name: str, id_to_seq: Dict[str, str], device="cuda"):
    # 自动寻找你当前目录里的文件
    candidate_files = [
        f"ids_{split_name}_family_v1.txt",
        f"{split_name}_ids.txt",
    ]
    
    split_file = None
    for fname in candidate_files:
        p = SPLIT_DIR / fname
        if p.exists():
            split_file = p
            break

    if split_file is None:
        raise FileNotFoundError(f"{split_name} split 文件未找到")

    print(f"[{split_name}] Using split file:", split_file)

    ids = load_id_list(split_file)
    print(f"[{split_name}] Total proteins:", len(ids))

    # 加载模型（一次即可）
    model = load_esmfold(device=device)

    # 遍历 ID
    for pid in tqdm(ids, desc=f"ESMFold {split_name}"):
        out_path = STRUCT_DIR / f"{pid}.pdb"

        # 已经存在 → 跳过
        if out_path.exists():
            continue

        if pid not in id_to_seq:
            print(f"[WARN] {pid} 不在 CSV 中，跳过")
            continue

        seq = id_to_seq[pid]

        try:
            predict_and_save_pdb(model, pid, seq, out_path, device=device)
        except Exception as e:
            print(f"[ERROR] {pid} 预测失败: {e}")
            continue


# =======================================================
# 主函数
# =======================================================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    id_to_seq = load_id_to_seq(CSV_PATH)

    for split in ["train", "val", "test"]:
        process_split(split, id_to_seq, device=device)

    print("🎉 全部结构预测完成！")
