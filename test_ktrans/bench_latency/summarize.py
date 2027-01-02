"""Rebuild summary.json and summary.csv for one KTransformers experiment group."""
from __future__ import annotations

import argparse

from latency_bench.summary import write_summaries


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect one KTransformers experiment group", allow_abbrev=False
    )
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args(argv)
    _, rows = write_summaries(args.run_dir)
    for row in rows:
        if row["status"] != "completed":
            print(
                f"{row['method_label']}/{row['scale_label']}: {row['status']} "
                f"(error={row.get('error_type')}, oom={row.get('is_oom')})"
            )
    print(f"Wrote summary.json and summary.csv: {len(rows)} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
