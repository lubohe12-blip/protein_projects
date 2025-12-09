import importlib
import torch
import traceback
from pathlib import Path


def check_module(name):
    try:
        importlib.import_module(name)
        print(f"[OK] {name} 已安装")
        return True
    except ImportError:
        print(f"[MISSING] {name} 未安装")
        return False


def check_gpu():
    print("\n=== GPU 检查 ===")
    if torch.cuda.is_available():
        device = torch.cuda.get_device_name(0)
        print(f"[OK] GPU 可用: {device}")
        print(f"CUDA 版本: {torch.version.cuda}")
        return True
    else:
        print("[ERROR] 没有检测到 CUDA GPU")
        return False


def check_esmfold_load():
    print("\n=== ESMFold 模型加载测试 ===")
    try:
        import esm
        model = esm.pretrained.esmfold_v1()[0]
        model.eval()

        # 禁用梯度
        for p in model.parameters():
            p.requires_grad_(False)

        print("[OK] 成功加载 ESMFold 模型")
        return True
    except Exception as e:
        print("[ERROR] ESMFold 加载失败:")
        traceback.print_exc()
        return False


def check_esmfold_inference():
    print("\n=== ESMFold 推理测试（简单序列）=== ")
    try:
        import esm
        model = esm.pretrained.esmfold_v1()[0].eval()

        seq = "MKTAYIAKQRQISFVKSHFSRQDILD"  # 一条假序列

        with torch.no_grad():
            pdb_str = model.infer_pdb(seq)

        print("[OK] 推理成功：模型可以从序列生成结构字符串")
        print(f"PDB 预览（前200字符）：\n{pdb_str[:200]}")
        return True
    except Exception as e:
        print("[ERROR] ESMFold 推理失败:")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("======================================")
    print("     ESMFold 环境自检脚本启动")
    print("======================================\n")

    print("=== 依赖包检查 ===")
    deps = [
        "omegaconf",
        "hydra",  # import name for hydra-core
        "einops",
        "fairscale",
        "transformers",
        "yaml",
        "numpy",
        "torch",
        "esm",
    ]

    missing = []
    for d in deps:
        if not check_module(d):
            missing.append(d)

    if missing:
        print("\n缺少以下依赖，请安装：")
        print("pip install " + " ".join(missing))
    else:
        print("\n所有依赖已安装 ✔")

    gpu_ok = check_gpu()
    fold_load_ok = check_esmfold_load()
    fold_inf_ok = check_esmfold_inference()

    print("\n======================================")
    if gpu_ok and fold_load_ok and fold_inf_ok:
        print("🎉  ESMFold 环境全部通过，可以安心批量预测结构！")
    else:
        print("❌  检查未通过，请根据上面错误信息修复环境")
    print("======================================")
