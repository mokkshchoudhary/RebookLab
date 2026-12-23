"""Exploration made AFTER the held-out data was opened. It supports no claim about unseen wording.

The decoder drops a change when the slot head says "set" and no value is labelled for that slot, and the agent then
asks. This script replays the stored models with two small repairs and counts valid bookings again:

    fallback   take the most likely unused value that fits the slot
    question   fallback, and when the agent has just asked about a slot, the only fitting value in the answer fills it

python scripts/explore_decoder.py --out artifacts/evidence/explore-decoder.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rebooklab.baselines import linear, rules
from rebooklab.contracts.dialogue import (
    ROLES_BY_KIND,
    Candidate,
    ChangeSet,
    HeadOutputs,
    Intent,
    Role,
    Slot,
    SlotOp,
    TurnInput,
)
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, Split
from rebooklab.data.io import open_test_split, read_split
from rebooklab.dialogue.decoder import decode
from rebooklab.evaluation import runner
from rebooklab.models import neural, pretrained

ARMS = ("as measured", "fallback", "question")
MODELS = ("rules", "linear-full-main-s17", "neural-full-main-s17", "neural-full-main-s29", "neural-full-main-s43")
SLOT_OF = {role: Slot(role.value) for role in Role if role.value in {slot.value for slot in Slot}}


def repaired(turn: TurnInput, candidates: tuple[Candidate, ...], heads: HeadOutputs, arm: str) -> HeadOutputs:
    roles = [
        max(ROLES_BY_KIND[c.kind], key=lambda r, s=scores.role: s.get(r, 0.0))
        for c, scores in zip(candidates, heads.candidates, strict=False)
    ]
    operations = dict(heads.slot_ops)
    found = list(heads.candidates)

    def fill(role: Role, index: int) -> None:
        roles[index] = role
        found[index] = found[index].model_copy(update={"role": {role: 1.0}})
        operations[SLOT_OF[role]] = {SlotOp.SET: 1.0}

    def fitting(role: Role) -> list[int]:
        return [i for i, c in enumerate(candidates[: len(roles)]) if role in ROLES_BY_KIND[c.kind]]

    top = {slot: max(scores, key=lambda op, s=scores: s[op]) for slot, scores in heads.slot_ops.items() if scores}
    wanted = {role for role, slot in SLOT_OF.items() if top.get(slot) is SlotOp.SET}
    for role in SLOT_OF:
        if role in roles or role not in wanted:
            continue
        free = [i for i in fitting(role) if roles[i] not in wanted]
        if free:
            fill(role, max(free, key=lambda i: heads.candidates[i].role.get(role, 0.0)))
    asked = next((role for role, slot in SLOT_OF.items() if slot is turn.last_question), None)
    intent = max(heads.intent, key=lambda i: heads.intent[i], default=Intent.OTHER)
    if arm == "question" and asked and intent not in (Intent.WITHDRAW, Intent.HANDOFF, Intent.QUESTION):
        only = fitting(asked)
        if len(only) == 1 and asked not in roles:
            fill(asked, only[0])
    return heads.model_copy(update={"slot_ops": operations, "candidates": tuple(found)})


def start(bundle: Path, arm: str) -> None:
    if arm != "as measured":

        def patched(turn: TurnInput, candidates: tuple[Candidate, ...], heads: HeadOutputs) -> ChangeSet:
            return decode(turn, candidates, repaired(turn, candidates, heads, arm))

        for module in (rules, linear, neural, pretrained):
            module.decode = patched  # type: ignore[attr-defined]
    runner._start_worker(bundle)


def count(bundle: Path, arm: str, records: list[DialogueRecord], workers: int) -> dict[str, float]:
    jobs = [("mandatory", None, records[i : i + 25]) for i in range(0, len(records), 25)]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=start, initargs=(bundle, arm)) as pool:
        rows = [row for part in pool.map(runner._work, jobs) for row in part]
    solvable = [row for row in rows if row.expected is ExpectedOutcome.BOOK]
    return {
        "valid_bookings": sum(row.valid_booking for row in solvable),
        "of": len(solvable),
        "false_confirmations": sum(row.false_confirmation for row in rows),
        "questions": sum(row.clarifications for row in rows),
        "conversations": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("artifacts/data/full-42"))
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    splits = {"validation": list(read_split(options.data, Split.VALIDATION))}
    reason = "exploration after the locked run"
    splits["test_challenge"] = list(open_test_split(options.data, Split.TEST_CHALLENGE, reason))
    rows = []
    for name, records in splits.items():
        for model in MODELS:
            for arm in ARMS:
                row = count(Path("artifacts/models") / model, arm, records, options.workers)
                rows.append({"split": name, "model": model, "arm": arm, **row})
                print(rows[-1], flush=True)
                note = "Made after the held-out data was opened. Exploration, not a test."
                options.out.write_text(json.dumps({"note": note, "rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
