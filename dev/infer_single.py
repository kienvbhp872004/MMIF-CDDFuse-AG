"""
Inference single image pair with CDDFuse-AG (AsymD-Comb-WAvg-SML).
Usage: python dev/infer_single.py --modal SPECT --id 40031

Runs the same code as evaluate_cddfuse.py, so the saved image is exactly the one that gets scored.
"""
import sys
import argparse
from pathlib import Path
from PIL import Image
import torch

REPO  = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "models" / "MMIF-CDDFuse"))

from evaluate_cddfuse import CDDFuseModel, run_inference

VARIANT = "AsymD-Comb-WAvg-SML"
CKPT = REPO / "results_v2" / VARIANT / "CDDFuse-AsymD-Comb-WAvg-SML_MIF_06-03-07-38.pth"

DSET_ROOT = REPO / "Havard-Medical-Image-Fusion-Datasets-main" / \
            "Havard-Medical-Image-Fusion-Datasets-main" / "MyDatasets"

OUT_ROOT = REPO / "results_v2" / VARIANT / "Fusion"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modal", default="SPECT", type=str.upper, choices=["CT", "PET", "SPECT"])
    parser.add_argument("--id",    default="40031")
    parser.add_argument("--ckpt",  default=str(CKPT))
    parser.add_argument("--out_dir", default=str(OUT_ROOT))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = CDDFuseModel(device, variant=VARIANT)
    model.load_weights(args.ckpt)

    base_path = DSET_ROOT / f"{args.modal}-MRI" / "test"
    mri_path  = base_path / "MRI" / f"{args.id}.png"
    src_path  = base_path / args.modal / f"{args.id}.png"
    print(f"MRI:   {mri_path}")
    print(f"Modal: {src_path}")

    _, out = run_inference(model, mri_path, src_path, args.modal, device)
    out_path = Path(args.out_dir) / f"{args.id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(out_path)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
