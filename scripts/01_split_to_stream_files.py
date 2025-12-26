# import argparse
# import os
# import time
# import math
# import pandas as pd


# def split_csv_to_batches(
#     input_csv: str,
#     out_dir: str,
#     batch_rows: int,
#     sleep_sec: float,
#     max_files: int | None,
# ) -> None:
#     os.makedirs(out_dir, exist_ok=True)

#     df = pd.read_csv(input_csv)
#     total_rows = len(df)
#     if total_rows == 0:
#         raise ValueError("Input CSV has 0 rows.")

#     num_batches = math.ceil(total_rows / batch_rows)
#     if max_files is not None:
#         num_batches = min(num_batches, max_files)

#     print(f"Loaded {total_rows} rows from: {input_csv}")
#     print(f"Writing {num_batches} micro-batch files to: {out_dir}")
#     print(f"Batch size: {batch_rows} rows | sleep_sec={sleep_sec}")

#     for i in range(num_batches):
#         start = i * batch_rows
#         end = min((i + 1) * batch_rows, total_rows)
#         batch_df = df.iloc[start:end].copy()

#         out_path = os.path.join(out_dir, f"batch_{i:05d}.csv")
#         batch_df.to_csv(out_path, index=False)

#         print(f"[{i+1}/{num_batches}] wrote {end-start} rows -> {out_path}")

#         if sleep_sec > 0:
#             time.sleep(sleep_sec)


# def main():
#     parser = argparse.ArgumentParser(description="Split a CSV into multiple micro-batch CSV files.")
#     parser.add_argument("--input_csv", required=True, help="Path to the full CSV.")
#     parser.add_argument("--out_dir", required=True, help="Output directory for micro-batch files.")
#     parser.add_argument("--batch_rows", type=int, default=5000, help="Rows per micro-batch file.")
#     parser.add_argument("--sleep_sec", type=float, default=0.0, help="Sleep between file writes to simulate streaming.")
#     parser.add_argument("--max_files", type=int, default=None, help="Optional limit on number of batch files.")
#     args = parser.parse_args()

#     split_csv_to_batches(
#         input_csv=args.input_csv,
#         out_dir=args.out_dir,
#         batch_rows=args.batch_rows,
#         sleep_sec=args.sleep_sec,
#         max_files=args.max_files,
#     )


# if __name__ == "__main__":
#     main()

import argparse
import time
from pathlib import Path
import pandas as pd


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def fmt_ts(ts):
    # Safe filename format
    return ts.strftime("%Y-%m-%dT%H-%M-%S")


def main():
    parser = argparse.ArgumentParser(
        description="Split CSV into streaming micro-batches partitioned by date/hour with datetime-based filenames."
    )
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--timestamp_col", default="timestamp")
    parser.add_argument("--batch_rows", type=int, default=5000)
    parser.add_argument("--sleep_sec", type=float, default=0.0)
    parser.add_argument("--sort", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    ensure_dir(out_root)

    df = pd.read_csv(args.input_csv)

    if args.timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{args.timestamp_col}' not found")

    # Parse + clean timestamp
    df[args.timestamp_col] = pd.to_datetime(df[args.timestamp_col], errors="coerce")
    df = df.dropna(subset=[args.timestamp_col])

    if args.sort:
        df = df.sort_values(args.timestamp_col)

    # Add partitions
    df["__date"] = df[args.timestamp_col].dt.date.astype(str)
    df["__hour"] = df[args.timestamp_col].dt.hour.astype(int)

    print(f"Rows after cleaning: {len(df)}")

    for (d, h), g in df.groupby(["__date", "__hour"], sort=True):
        part_dir = out_root / f"date={d}" / f"hour={h:02d}"
        ensure_dir(part_dir)

        g = g.drop(columns=["__date", "__hour"])

        n = len(g)
        for i in range(0, n, args.batch_rows):
            batch = g.iloc[i : i + args.batch_rows]

            start_ts = batch[args.timestamp_col].min()
            end_ts = batch[args.timestamp_col].max()

            fname = f"batch_{fmt_ts(start_ts)}_to_{fmt_ts(end_ts)}.csv"
            out_path = part_dir / fname

            batch.to_csv(out_path, index=False)

            print(
                f"Wrote {out_path} | rows={len(batch)} | "
                f"range={start_ts} → {end_ts}"
            )

            if args.sleep_sec > 0:
                time.sleep(args.sleep_sec)

    print("Done splitting into datetime-named streaming batches.")


if __name__ == "__main__":
    main()
