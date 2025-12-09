import re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

# =============================
# 路径设置
# =============================
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "ec_data_raw.tsv"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(exist_ok=True, parents=True)

print("读取 GraphEC 原始数据:", RAW_PATH)
df = pd.read_csv(RAW_PATH, sep="\t")

print("原始行数:", len(df))
print("唯一 ID 数:", df["ID"].nunique())

# 强制按 ID 去重
df = df.drop_duplicates(subset=["ID"]).reset_index(drop=True)

# =============================
# 解析 EC_raw
# =============================
def parse_ec_list(ec_raw):
    if pd.isna(ec_raw):
        return []
    return [e.strip() for e in str(ec_raw).split(";") if e.strip()]

df["EC_list_raw"] = df["EC_raw"].apply(parse_ec_list)

# =============================
# EC 转 Level-3
# =============================
def to_level3(ec):
    parts = ec.split(".")
    if len(parts) < 3:
        return None
    return ".".join(parts[:3])

def convert_list(ec_list):
    return [to_level3(ec) for ec in ec_list if to_level3(ec)]

df["EC_list"] = df["EC_list_raw"].apply(convert_list)

# 丢掉没有 EC 标签的
df = df[df["EC_list"].apply(len) > 0].reset_index(drop=True)
print("转换 EC level-3 后行数:", len(df))

# =============================
# 构建标签空间
# =============================
all_ecs = [ec for ecs in df["EC_list"] for ec in ecs]
unique_ecs = sorted(set(all_ecs))
print("Level-3 EC 类别数:", len(unique_ecs))

ec2idx = {ec: i for i, ec in enumerate(unique_ecs)}
num_labels = len(ec2idx)

# =============================
# 构建 multi-hot label matrix
# =============================
N = len(df)
label_matrix = np.zeros((N, num_labels), dtype=np.int8)

for i, ecs in enumerate(df["EC_list"]):
    for ec in ecs:
        label_matrix[i, ec2idx[ec]] = 1

# =============================
# 保存结果
# =============================
df["EC_list_str"] = df["EC_list"].apply(lambda x: ";".join(x))

df[["ID", "Sequence", "EC_list_str"]].to_csv(
    PROC_DIR / "ec_data_cleaned_level3.csv", index=False
)

np.save(PROC_DIR / "ec_label_matrix_level3.npy", label_matrix)

pd.DataFrame(
    [{"EC": ec, "index": idx} for ec, idx in ec2idx.items()]
).to_csv(PROC_DIR / "ec_label_map_level3.tsv", sep="\t", index=False)

print("清洗完成！")
print("输出文件：")
print(" -", PROC_DIR / "ec_data_cleaned_level3.csv")
print(" -", PROC_DIR / "ec_label_matrix_level3.npy")
print(" -", PROC_DIR / "ec_label_map_level3.tsv")
