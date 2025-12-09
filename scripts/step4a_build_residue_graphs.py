import os
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from tqdm import tqdm
from Bio.PDB import PDBParser

# =======================================================
# 路径配置（按你之前的习惯）
# =======================================================
ROOT = Path(__file__).resolve().parents[1]  # 假设 scripts/ 下放这个文件
DATA_DIR = ROOT / "data"
STRUCT_DIR = DATA_DIR / "structures" / "pdb"
PROC_DIR = DATA_DIR / "processed"
GRAPH_DIR = PROC_DIR / "graphs_residue"
SPLIT_DIR = DATA_DIR / "splits"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# =======================================================
# 氨基酸字典（用于 aa_types 编码）
# =======================================================
AA_LIST = [
    "A", "R", "N", "D", "C",
    "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P",
    "S", "T", "W", "Y", "V",
]
AA_TO_ID: Dict[str, int] = {aa: i for i, aa in enumerate(AA_LIST)}
UNK_AA_ID = len(AA_LIST)  # 未知氨基酸


def load_id_list(split_file: Path) -> List[str]:
    ids = []
    with open(split_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(line)
    return ids


# =======================================================
# 解析 PDB -> 残基信息
# =======================================================
def parse_pdb_residues(pdb_path: Path):
    """
    返回：
      coords: (L, 3) Cα 坐标
      chain_ids: (L,) int
      aa_ids: (L,) int
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))

    coords = []
    chain_ids = []
    aa_ids = []

    chain_id_map: Dict[str, int] = {}  # 把链 ID 映射成 0,1,2,...
    chain_counter = 0

    for model in structure:
        # 默认只用第一个 model
        for chain in model:
            chain_id_str = chain.id
            if chain_id_str not in chain_id_map:
                chain_id_map[chain_id_str] = chain_counter
                chain_counter += 1
            chain_int = chain_id_map[chain_id_str]

            for residue in chain:
                # 跳过水/异构体等
                hetfield, resseq, icode = residue.id
                if hetfield != " ":
                    continue

                resname = residue.get_resname().strip()
                # 转成 one-letter，如果失败就标记 unknown
                aa_one = three_to_one_safe(resname)
                aa_id = AA_TO_ID.get(aa_one, UNK_AA_ID)

                # 必须有 Cα
                if "CA" not in residue:
                    continue
                ca_atom = residue["CA"]
                coord = ca_atom.get_coord()  # (3,)

                coords.append(coord)
                chain_ids.append(chain_int)
                aa_ids.append(aa_id)

        # 只用第一个 model
        break

    if len(coords) == 0:
        raise ValueError(f"No valid residues found in {pdb_path}")

    coords = np.stack(coords, axis=0).astype(np.float32)       # (L, 3)
    chain_ids = np.array(chain_ids, dtype=np.int32)            # (L,)
    aa_ids = np.array(aa_ids, dtype=np.int32)                  # (L,)

    return coords, chain_ids, aa_ids


def three_to_one_safe(resname: str) -> str:
    """
    简单 3-letter → 1-letter 映射，不追求覆盖所有奇葩残基。
    """
    resname = resname.upper()
    mapping = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    }
    return mapping.get(resname, "X")


# =======================================================
# 构建图：半径图（radius graph）
# =======================================================
def build_radius_graph(coords: np.ndarray, cutoff: float = 8.0) -> np.ndarray:
    """
    输入:
      coords: (L, 3)
    输出:
      edge_index: (2, E) int64
      （无向图：i->j 和 j->i 都存在，i != j）
    """
    L = coords.shape[0]
    # 计算距离矩阵
    diff = coords[:, None, :] - coords[None, :, :]  # (L, L, 3)
    dist2 = np.sum(diff * diff, axis=-1)            # (L, L)
    cutoff2 = cutoff * cutoff

    # 邻接矩阵（排除对角线）
    mask = (dist2 <= cutoff2)
    np.fill_diagonal(mask, False)

    src, dst = np.where(mask)  # 一维索引
    edge_index = np.stack([src, dst], axis=0).astype(np.int64)  # (2, E)
    return edge_index


def save_graph_npz(
    out_path: Path,
    coords: np.ndarray,
    chain_ids: np.ndarray,
    aa_ids: np.ndarray,
    edge_index: np.ndarray,
):
    """
    存成 npz，后续 PyTorch Dataset 直接加载。
    """
    res_ids = np.arange(coords.shape[0], dtype=np.int32)
    np.savez_compressed(
        out_path,
        coords=coords,          # (L, 3)
        chain_ids=chain_ids,    # (L,)
        aa_types=aa_ids,        # (L,)
        res_ids=res_ids,        # (L,)
        edge_index=edge_index,  # (2, E)
    )


# =======================================================
# 主函数
# =======================================================
def process_split(split_name: str, cutoff: float = 8.0):
    split_file = SPLIT_DIR / f"{split_name}_ids.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    ids = load_id_list(split_file)
    print(f"[{split_name}] total proteins: {len(ids)}")

    for pid in tqdm(ids, desc=f"Building graphs ({split_name})"):
        pdb_path = STRUCT_DIR / f"{pid}.pdb"
        if not pdb_path.exists():
            print(f"  [WARN] PDB not found: {pdb_path}, skip")
            continue

        out_path = GRAPH_DIR / f"{pid}.npz"
        if out_path.exists():
            # 已经处理过就跳过
            continue

        try:
            coords, chain_ids, aa_ids = parse_pdb_residues(pdb_path)
            edge_index = build_radius_graph(coords, cutoff=cutoff)
            save_graph_npz(out_path, coords, chain_ids, aa_ids, edge_index)
        except Exception as e:
            print(f"  [ERROR] Failed on {pid}: {e}")


if __name__ == "__main__":
    # 你可以按需改 split 名称
    for split in ["train", "val", "test"]:
        process_split(split, cutoff=8.0)
