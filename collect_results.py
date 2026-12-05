"""Collect fixed-checkpoint evaluation reports into auditable comparison tables."""

import argparse
from pathlib import Path

from utils.result_collection import collect_reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", required=True, help="Evaluation JSON files, directories, or quoted glob patterns")
    parser.add_argument("--output", required=True, help="Directory for comparison.json/.csv/.md")
    args = parser.parse_args(argv)
    try:
        report = collect_reports(args.reports, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    summary = report["summary"]
    print(f"Collected {summary['input_reports']} reports, {summary['experiments']} experiments, "
          f"{summary['unique_rows']} unique rows; output={Path(args.output).resolve()}")
    return report


if __name__ == "__main__":
    main()
