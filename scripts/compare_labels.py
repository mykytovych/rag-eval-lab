"""Compare the judge's verdicts with the manual labels (ADR-017).

Usage: uv run python scripts/compare_labels.py RUN_DIR

Reads RUN_DIR/labels.yaml and RUN_DIR/verdicts.jsonl, writes RUN_DIR/agreement.json and prints
every disagreement.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from rag_eval_lab.eval.agreement import measure_agreement


def main(run_dir: Path) -> None:
    labels = yaml.safe_load((run_dir / "labels.yaml").read_text(encoding="utf-8"))
    lines = (run_dir / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
    verdicts = {record["id"]: record["verdict"] for record in map(json.loads, lines)}

    report = {}
    for name in ("correct", "grounded"):
        for label in labels:
            if not isinstance(label[name], bool):
                raise SystemExit(f"{label['id']}: `{name}` must be yes or no")
            if verdicts.get(label["id"]) is None:
                raise SystemExit(f"{label['id']} has no verdict")
        agreement = measure_agreement(
            [label[name] for label in labels], [verdicts[label["id"]][name] for label in labels]
        )
        disagreements = [x["id"] for x in labels if x[name] != verdicts[x["id"]][name]]
        report[name] = {**asdict(agreement), "disagreements": disagreements}

        print(f"\n{name}: {json.dumps(asdict(agreement), indent=2)}")
        for label in labels:
            if label["id"] in disagreements:
                print(f"- {label['id']}: human {label[name]}, judge {not label[name]}")
                print(f"  human note: {label['note']}")
                print(f"  judge reason: {verdicts[label['id']]['reason']}")

    text = json.dumps(report, indent=2) + "\n"
    (run_dir / "agreement.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
