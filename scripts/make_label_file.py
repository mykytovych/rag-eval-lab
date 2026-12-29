"""Write the answers to label by hand, without the judge's verdicts (ADR-017).

Usage: uv run python scripts/make_label_file.py GOLDEN_YAML RUN_DIR OUT_YAML

Draws 30 of the judged answers with a fixed seed, stratified by question kind. Refuses to
overwrite an existing file, which may already hold labels.
"""

import json
import sys
from pathlib import Path

import yaml

from rag_eval_lab.eval.golden import load_golden
from rag_eval_lab.eval.labelling import load_judgeable, stratified_sample
from rag_eval_lab.index import load_index

SAMPLE_SIZE = 30
SEED = 0

HEADER = """\
# Label each answer without looking at the judge's verdicts (verdicts.jsonl).
# Fill in `correct` and `grounded` with yes or no; `note` is optional.
#
# correct:  yes if the answer agrees with the reference on everything the question asks.
#           Different wording and additional true details are fine.
#           no if it contradicts the reference or misses something the question asks for.
# grounded: yes if every claim in the answer is stated in or follows directly from the excerpts.
#           no if any claim is not supported by them, even if it is true.
"""


class _Dumper(yaml.SafeDumper):
    """Writes multi-line text as readable blocks."""


def _text(dumper: yaml.SafeDumper, text: str) -> yaml.ScalarNode:
    style = "|" if "\n" in text else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", text, style=style)


_Dumper.add_representer(str, _text)


def main(golden_path: Path, run_dir: Path, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists and may hold labels; delete it first to start again")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    index = load_index(Path("data/index") / run["index"])
    if index is None:
        raise SystemExit(f"no index {run['index']}; run `rag-eval-lab ingest` first")
    answers = load_judgeable(
        run_dir / "answers.jsonl", load_golden(golden_path).items, index.chunks
    )
    by_id = {item.id: (item, generated) for item, generated in answers}
    sample = stratified_sample({i: str(a[0].kind) for i, a in by_id.items()}, SAMPLE_SIZE, SEED)

    entries = []
    for item_id in sample:
        item, generated = by_id[item_id]
        cited = {n: generated.chunks[n - 1] for n in generated.answer.citations}
        entries.append(
            {
                "id": item_id,
                "question": item.question,
                "reference_answer": item.reference_answer,
                "answer": generated.answer.text,
                "correct": None,
                "grounded": None,
                "note": None,
                "cited_excerpts": {f"[{n}] {c.doc_id}": c.text for n, c in cited.items()},
            }
        )
    body = "\n".join(
        yaml.dump([e], Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)
        for e in entries
    )
    out.write_text(HEADER + "\n" + body, encoding="utf-8", newline="\n")
    print(f"{len(entries)} answers to label in {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
