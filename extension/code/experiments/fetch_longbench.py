import argparse
import os
import shutil
import zipfile

from huggingface_hub import hf_hub_download

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
NEEDED = ["qasper", "hotpotqa", "gov_report", "trec", "lcc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(REPO, "data", "longbench", "data"))
    args = ap.parse_args()
    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    if all(os.path.getsize(os.path.join(outdir, f"{t}.jsonl")) > 0
           for t in NEEDED if os.path.exists(os.path.join(outdir, f"{t}.jsonl"))) \
            and all(os.path.exists(os.path.join(outdir, f"{t}.jsonl")) for t in NEEDED):
        print(f"All required tasks already present in {outdir}")
        return

    print("Downloading THUDM/LongBench/data.zip ...")
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")

    with zipfile.ZipFile(zpath) as z:
        members = z.namelist()
        for m in members:
            if not m.endswith(".jsonl"):
                continue
            name = os.path.basename(m)
            with z.open(m) as src, open(os.path.join(outdir, name), "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  extracted {name}")

    missing = [t for t in NEEDED if not os.path.exists(os.path.join(outdir, f"{t}.jsonl"))]
    if missing:
        raise SystemExit(f"still missing: {missing} (zip members: {members})")
    print(f"\nDone. Set:  export LONGBENCH_DATA={outdir}")


if __name__ == "__main__":
    main()
