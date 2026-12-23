"""Render an evidence-led dataset card from the current generator manifest."""

# Ruff's line-length rule treats Markdown prose inside the template as Python source.
# ruff: noqa: E501

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _table(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _label_tables(labels: dict[str, int]) -> str:
    heads: dict[str, list[tuple[str, str]]] = {}
    for label, count in labels.items():
        head, value = label.split(":", 1)
        heads.setdefault(head, []).append((value, str(count)))
    return "\n\n".join(
        f"### {head.replace('_', ' ').title()}\n\n" + _table(("Label", "Count"), sorted(rows))
        for head, rows in sorted(heads.items())
    )


def render_card(manifest: dict[str, Any]) -> str:
    """Return a readable card; direct indexing makes incomplete manifests fail loudly."""
    sizes = manifest["sizes"]
    mixture = manifest["mixture"]
    overlap = manifest["overlap"]
    hashes = manifest["split_sha256"]
    percentiles = manifest["context_length_percentiles"]
    labels = manifest["label_frequencies"]
    tags = manifest["tag_counts"]
    outcomes = manifest["outcomes"]
    misses = manifest["candidate_misses"]
    rejected = manifest["rejected_attempts"]
    checks = {
        "groups in two splits": overlap["groups_in_two_splits"],
        "conversations in two splits": overlap["conversations_in_two_splits"],
        "challenge families seen elsewhere": overlap["challenge_families_seen_elsewhere"],
        "challenge routes seen elsewhere": overlap["challenge_routes_seen_elsewhere"],
    }
    overlap_rows = [
        (name, "PASS" if not values else "FAIL — " + ", ".join(map(str, values))) for name, values in checks.items()
    ]
    held_out = sorted(name for name, splits in overlap["families"].items() if "test_challenge" in splits)
    mixture_rows = [(name.replace("_", " "), f"{share:.0%}") for name, share in mixture["kinds"].items()]
    splits = sorted(tags)
    tag_names = sorted({tag for values in tags.values() for tag in values})
    tag_rows = [(tag, *(str(tags[split].get(tag, 0)) for split in splits)) for tag in tag_names]
    miss_rows = [(name, str(count)) for name, count in sorted(misses.items())] or [("None recorded", "0")]
    rejection_rows = [(reason, str(count)) for reason, count in sorted(rejected.items())] or [("None recorded", "0")]
    near = manifest["near_duplicate_flags"]
    return f"""# RebookLab dialogue dataset card

This is a synthetic dataset for a local simulator. It contains no real passenger or airline data. A record is one complete scripted conversation and its fictional booking world, hidden traveller goal, labelled turns, and expected outcome. The generator creates a hidden goal and world, lets a simulated passenger talk to the real agent using a gold state predictor, and keeps the record only when the independent checker verifies the final world against the goal. Labels come from the goal and rendered passenger wording, not from the evaluated predictor.

## Realised build

- Profile: `{manifest["profile"]}`; seed: `{manifest["seed"]}`; generator version: `{manifest["generator_version"]}`.
- Dataset fingerprint: `{manifest["fingerprint"]}`; records: {sum(sizes.values())}; turns: {manifest["turns"]}; distinct groups: {manifest["groups"]}; ambiguous cases: {manifest["ambiguous_cases"]}.
- Context length is the number of prior history items supplied for a turn: p50 {percentiles["p50"]}, p90 {percentiles["p90"]}, p99 {percentiles["p99"]}.

| Split | Records | SHA-256 |
| --- | ---: | --- |
{chr(10).join(f"| {name} | {count} | `{hashes[name]}` |" for name, count in sorted(sizes.items()))}

## Planned mixture and realised outcomes

The generator draws a kind of scenario for every group, then retries until the independent checker accepts the result.
In addition {mixture["counterfactual_share"]:.0%} of the groups are counterfactual pairs, {mixture["paraphrase_share"]:.0%} are told twice in other words, and {mixture["shock_share_of_book"]:.0%} of the
bookable ones get a fault.

{_table(("Kind drawn", "Share"), mixture_rows)}

What the finished dialogues have to end in:

{_table(("Outcome", "Dialogues"), [(name.replace("_", " "), str(count)) for name, count in sorted(outcomes.items())])}

## Label frequencies by prediction head

Counts below are over labelled turns and candidates. Operation labels include the slot in the label.

{_label_tables(labels)}

## Tags by split

A dialogue can have several tags.

{_table(("Tag", *splits), tag_rows)}

## Candidate coverage

Candidate miss rate: {manifest["candidate_miss_rate"]}. The candidate finder and the phrasing families were written for each other, so a low rate here says little about real wording. Misses by slot:

{_table(("Slot", "Misses"), miss_rows)}

A candidate miss means the shared candidate generator did not propose the correct value span for a gold change. That example cannot be recovered by any predictor assigning roles to candidates, so it counts as a failure in candidate recall and the affected value and joint-state scores.

## Rejected generation attempts

{_table(("Reason", "Attempts"), rejection_rows)}

## Leakage and overlap checks

These are results from this manifest. A non-empty list is reported as a failure.

{_table(("Check", "Result"), overlap_rows)}

Challenge language families held out from the other splits: {", ".join(f"`{name}`" for name in held_out) or "none listed"}.

Paraphrases, counterfactual siblings, and variants of a world share a group and stay in one split. Exact full-context duplicates are excluded. Common short replies can recur when their full conversation context differs. Near-opening duplicates against training above the five-word-shingle Jaccard threshold are dropped from held-out generation and recorded here: {len(near)} flagged attempts; the flag list is stored in the manifest. The public demo and its near-duplicates are not included in scored sets.

## Authored data

The separate authored pack contains 74 scenarios written by a coding agent, independently of the procedural renderer. They are never called human data. No human-written data exists yet.

## Known limits

The generator cannot represent:

- Speech recognition errors, for example: “I said fifteen thirty, but the transcript says fifty thirty.”
- Code-switching, for example: “Can we leave después de las seis?”
- Two people disagreeing in one chat, for example: “I want the early flight, but my partner refuses to leave before noon.”
- Overnight trips, for example: “Put us on the morning connection tomorrow and a hotel tonight.”
- Children or special assistance needs, for example: “One passenger is six and another needs wheelchair assistance.”
- Refunds, for example: “Cancel the replacement and refund the original fare.”
- Sarcasm, for example: “Wonderful, another six-hour layover, just what I wanted.”
- A passenger changing who is travelling, for example: “My brother is coming instead of me.”
- Dates, for example: “Move us to Friday the 18th.”
- Vague times such as “after lunch”, for example: “We can leave after lunch if that helps.”

A passenger sometimes leaves a wish out of the opening and raises it only when an offer breaks a firm limit. A soft preference may therefore never be said, and even perfect understanding then books a route that is not the best one for the hidden goal.

Times without am or pm use a fixed rule: 1 through 7 means afternoon; 8 through 11 means morning. All worlds are fictional and constrained to the simulator's one-day schedule; results make no claims about real passengers or airlines.
"""


def write_card(manifest: dict[str, Any] | str | Path, output: str | Path) -> Path:
    """Write a card from a manifest object or JSON path and return its path."""
    data = json.loads(Path(manifest).read_text(encoding="utf-8")) if isinstance(manifest, (str, Path)) else manifest
    target = Path(output)
    target.write_text(render_card(data), encoding="utf-8")
    return target
