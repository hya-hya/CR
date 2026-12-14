"""校验已安装的 V4 依赖、随库数据和可选的自有权重。"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="要检查的自有 V4 权重")
    parser.add_argument("--checkpoint-sha256", help="可选的权重摘要")
    args = parser.parse_args()
    if args.checkpoint_sha256 is not None and args.checkpoint is None:
        parser.error("--checkpoint-sha256 需要与 --checkpoint 一起使用")

    import torch
    from native_runner.competitive_data import _manifest, load_competitive_data

    torch.set_num_threads(1)
    for name in _manifest()["files"]:
        load_competitive_data(name)
    print("随库数据的固定摘要全部通过验证", flush=True)
    if args.checkpoint is not None:
        from native_runner.training.v4.policy_session import load_policy_v4

        loaded = load_policy_v4(args.checkpoint, device="cpu", expected_sha256=args.checkpoint_sha256)
        print(f"V4 权重可在 CPU 上加载，训练步 {loaded.update_step}，SHA-256 {loaded.checkpoint_sha256}")
    print(f"安装检查完成，PyTorch {torch.__version__}，CUDA {'可用' if torch.cuda.is_available() else '不可用'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
