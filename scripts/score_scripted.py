"""Score a predictor turn by turn on development data and print its commonest mistakes.

Only train and validation can be named: the test splits stay sealed while anything is being tuned.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rebooklab.baselines.rules import RulesPredictor
from rebooklab.data.io import read_split
from rebooklab.models.registry import load_predictor


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/data/full-42"))
    parser.add_argument("--split", choices=["train", "validation"], default="validation")
    parser.add_argument("--model", type=Path, help="bundle directory; the rules baseline when left out")
    parser.add_argument("--limit", type=int, default=0, help="score only this many dialogues")
    parser.add_argument("--examples", type=int, default=3, help="failures to print per kind of mistake")
    args = parser.parse_args()
    predictor = load_predictor(args.model) if args.model else RulesPredictor()

    hits: Counter[str] = Counter()
    mistakes: dict[str, list[str]] = defaultdict(list)
    turns = 0
    for number, record in enumerate(read_split(args.data, args.split)):
        if args.limit and number >= args.limit:
            break
        for turn in record.turns:
            turns += 1
            gold, found = turn.gold, predictor.predict(turn.input).changeset
            said = f"[{record.id}/{turn.turn_index}] {turn.input.utterance}"

            def facts(changeset):  # type: ignore[no-untyped-def]
                return {c.slot: (c.operation, c.value, c.comparison, c.basis, c.modality) for c in changeset.changes}

            wanted, got = facts(gold), facts(found)
            same = {
                "intent": gold.intent is found.intent,
                "decision": gold.decision is found.decision and gold.option_ref == found.option_ref,
                "changes": wanted == got,
            }
            hits.update(name for name, right in same.items() if right)
            hits["exact"] += all(same.values())
            if not same["intent"]:
                mistakes[f"intent {gold.intent.value} -> {found.intent.value}"].append(said)
            if not same["decision"]:
                mistakes[
                    f"decision {gold.decision.value} {gold.option_ref} -> {found.decision.value} {found.option_ref}"
                ].append(said)
            for slot in wanted.keys() | got.keys():
                if wanted.get(slot) != got.get(slot):
                    kind = "missed" if slot not in got else "invented" if slot not in wanted else "wrong"
                    detail = f"\n      gold {wanted.get(slot)}\n      got  {got.get(slot)}"
                    mistakes[f"{kind} {slot.value}"].append(said + detail)

    print(f"{args.split}: {turns} turns")
    for name in ("exact", "changes", "intent", "decision"):
        print(f"  {name:9} {hits[name] / turns:6.1%}")
    for kind, seen in sorted(mistakes.items(), key=lambda item: -len(item[1])):
        print(f"{len(seen):5}  {kind}")
        # Spread the examples over the split so that one dialogue does not fill the list.
        for text in seen[:: max(1, len(seen) // max(1, args.examples))][: args.examples]:
            print(f"      {text}")


if __name__ == "__main__":
    main()
