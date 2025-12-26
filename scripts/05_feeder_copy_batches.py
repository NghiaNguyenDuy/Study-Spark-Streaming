import argparse
import os
import shutil
import time
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source_dir", required=True, help="Where batch_*.csv are stored (prepared ahead).")
    p.add_argument("--stream_dir", required=True, help="Streaming watch folder (Spark reads from here).")
    p.add_argument("--sleep_sec", type=float, default=0.5, help="Delay between file drops.")
    p.add_argument("--loop", action="store_true", help="Loop forever (good for demos).")
    args = p.parse_args()

    src = Path(args.source_dir)
    dst = Path(args.stream_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # batches = sorted(src.glob("batch_*.csv"))
    batches = sorted(Path(args.source_dir).rglob("batch_*.csv"))

    if not batches:
        raise ValueError(f"No batch_*.csv found in {src}")

    print(f"Found {len(batches)} batch files in {src}")
    print(f"Dropping into stream folder: {dst}")

    while True:
        for f in batches:
            out = dst / f.name
            # Avoid overwrite if already exists
            if out.exists():
                continue
            shutil.copy2(f, out)
            print(f"Dropped: {out}")
            time.sleep(args.sleep_sec)

        if not args.loop:
            break

        # If looping, wait a bit then start again (or clear stream_dir if you want)
        time.sleep(2.0)

if __name__ == "__main__":
    main()
