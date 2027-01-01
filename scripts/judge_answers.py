"""Judge the saved answers of a run with the judge of ADR-019.

Usage: uv run python scripts/judge_answers.py GOLDEN_YAML RUN_DIR

Reads RUN_DIR/answers.jsonl and appends to RUN_DIR/verdicts.jsonl, so an interrupted run continues
where it stopped. Refusals and failed answers are not judged. A verdict is null if the judge did
not finish or its reply cannot be read. Verdicts are not printed: the answers are labelled by hand
without seeing them (ADR-017).
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from rag_eval_lab.eval.golden import load_golden
from rag_eval_lab.eval.judge import judge_answer
from rag_eval_lab.eval.labelling import load_judgeable
from rag_eval_lab.index import load_index
from rag_eval_lab.llm import JUDGE_MODEL, OllamaLLM, UnfinishedReplyError

# All layers of the judge. Ollama puts only 23 of 37 on a 4 GB GPU, and the rest slows down as the
# reply grows: 4.5 tokens/s near the end of the context instead of 32. With all 37 and the context
# below about 0.25 GB of the GPU stays free; lower this if the model does not load.
GPU_LAYERS = 37
# The judge thinks longer than the generator: 11 of 49 replies did not finish within 4096 tokens.
# Its prompts are at most about 1500 tokens.
NUM_CTX = 8192
MAX_REPLY_TOKENS = 6144


def main(golden_path: Path, run_dir: Path) -> None:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    index = load_index(Path("data/index") / run["index"])
    if index is None:
        raise SystemExit(f"no index {run['index']}; run `rag-eval-lab ingest` first")
    answers = load_judgeable(
        run_dir / "answers.jsonl", load_golden(golden_path).items, index.chunks
    )
    llm = OllamaLLM(
        JUDGE_MODEL,
        gpu_layers=GPU_LAYERS,
        num_ctx=NUM_CTX,
        max_reply_tokens=MAX_REPLY_TOKENS,
    )

    out = run_dir / "verdicts.jsonl"
    lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    done = {json.loads(line)["id"] for line in lines}
    for n, (item, generated) in enumerate(answers, 1):
        if item.id in done:
            continue
        started = time.perf_counter()
        try:
            verdict = judge_answer(llm, item, generated)
        except UnfinishedReplyError:
            verdict = None
        record = {
            "id": item.id,
            "judge": llm.model_id,
            "verdict": asdict(verdict) if verdict else None,
            "seconds": round(time.perf_counter() - started, 1),
        }
        with out.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record) + "\n")
        print(f"{n}/{len(answers)} {item.id}: {record['seconds']}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
