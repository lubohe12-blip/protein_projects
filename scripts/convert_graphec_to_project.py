import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GRAPHEC_DIR = ROOT / "GraphEC" / "EC_number" / "data" / "datasets"
OUT_RAW = ROOT / "data" / "raw"
OUT_RAW.mkdir(parents=True, exist_ok=True)

OUT_SPLIT = ROOT / "data" / "splits"
OUT_SPLIT.mkdir(parents=True, exist_ok=True)

def load_graphcsv(path):
    """
    GraphEC 文件现在是 "Entry\\tEC number\\tSequence"
    需要手动把 '\\t' 替换成 真正的 '\t'
    """
    fixed_lines = []
    with open(path, "r") as f:
        for line in f:
            fixed_lines.append(line.replace("\\t", "\t"))

    # 用 pandas 从字符串列表读取
    from io import StringIO
    text = "".join(fixed_lines)
    df = pd.read_csv(StringIO(text), sep="\t")
    return df


# =====================================
# 1. 读取 Training_set.csv
# =====================================
train_df = load_graphcsv(GRAPHEC_DIR / "Training_set.csv")
train_df = train_df.rename(columns={
    "Entry": "ID",
    "EC number": "EC_raw",
    "Sequence": "Sequence",
})

print("Train 数据：", train_df.shape)
print(train_df.head())


# =====================================
# 2. NEW-392
# =====================================
test_new = load_graphcsv(GRAPHEC_DIR / "NEW-392.csv")
test_new = test_new.rename(columns={
    "Entry": "ID",
    "EC number": "EC_raw",
    "Sequence": "Sequence",
})
test_new["split"] = "test"

print("NEW-392 测试集：", test_new.shape)


# =====================================
# 3. Price-149
# =====================================
test_price = load_graphcsv(GRAPHEC_DIR / "Price-149.csv")
test_price = test_price.rename(columns={
    "Entry": "ID",
    "EC number": "EC_raw",
    "Sequence": "Sequence",
})
test_price["split"] = "test2"

print("Price-149 测试集：", test_price.shape)


# =====================================
# 4. train/val split
# =====================================
train_df["split"] = "train"
val_df = train_df.sample(frac=0.1, random_state=42)
train_df2 = train_df.drop(val_df.index)

val_df["split"] = "val"

print("Train:", train_df2.shape)
print("Val:", val_df.shape)


# =====================================
# 5. 合并并输出 raw/ec_data_raw.tsv
# =====================================
all_df = pd.concat([train_df2, val_df, test_new, test_price], ignore_index=True)
print("总数据量：", all_df.shape)

out_file = OUT_RAW / "ec_data_raw.tsv"
all_df.to_csv(out_file, sep="\t", index=False)
print("已写入:", out_file)


# =====================================
# 6. 输出 split 文件
# =====================================
def save_ids(name, ids):
    with open(OUT_SPLIT / name, "w") as f:
        for x in ids:
            f.write(x + "\n")

save_ids("ids_train_family_v1.txt", train_df2["ID"].tolist())
save_ids("ids_val_family_v1.txt", val_df["ID"].tolist())
save_ids("ids_test_family_v1.txt", test_new["ID"].tolist())
save_ids("ids_test2_family_v1.txt", test_price["ID"].tolist())

split_df = all_df[["ID", "split"]]
split_df.to_csv(OUT_SPLIT / "ec_family_split_v1.tsv", sep="\t", index=False)

print("Split 文件已生成。全部完成！")
