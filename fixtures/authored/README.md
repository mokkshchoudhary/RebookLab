# Authored dialogue pack

`pack.yaml` contains 74 coding-agent-authored scripted conversations and 124 turns, written independently of the procedural
renderer. It is not a human benchmark and must be reported separately as `test_authored`. Scenarios use fictional
airport names, short independent service worlds, and a gold state derived from the last labelled turn. Ambiguous
wording is labelled as ambiguous rather than forced into a confident interpretation.

The 24 additions (`auth-051` through `auth-074`) are three-turn conversations covering revised instructions,
clarification answers, quote questions, consent boundaries, withdrawal, handoff and irrelevant numbers. The pack stays
in one file because `load_authored` accepts one YAML file and the requested edit scope does not permit changing the
loader.

## YAML case format

The root has a `scenarios` list. Each scenario has a stable `id`, `title`, `hard_note`, `tags`, `booking`, `airports`
and one or more `turns`. A booking contains airport IDs and `party_size`; each airport has an `id` and display `name`.
Each turn contains `utterance`, optional `last_question` (a `Slot` value), optional `active_quote` (`QuoteSummary`),
optional `agent_text`, and `gold`. Gold contains `intent`, `decision`, optional `option_ref`, and `changes`. Each
change uses contract names for `slot` and `operation`, plus applicable `value`, `comparison`, `basis`, `modality`, and
an `evidence` substring. If that substring appears more than once, `occurrence` is a zero-based occurrence index.
Evidence must match the utterance exactly. State is folded in turn order. Unmentioned slots are kept; use `clear` to
remove a value and `ambiguous` when the interpretation is unresolved.

## Human JSONL import

`import_human(path)` accepts one JSON object per line with the same scenario keys and nested turn format, plus
`annotator_alias` and `consent: true`. The alias is provenance metadata and is not placed in model input. E-mail
addresses and phone numbers in turn content are rejected. Imports are labelled `human-imported` only after those
checks; the checked-in pack remains coding-agent-authored. Do not include names or other personal data in an import.

Example shape (illustrative only):

```json
{"id":"local-001","annotator_alias":"reviewer-7","consent":true,"title":"Changed deadline","hard_note":"A revision follows an offer.","tags":["revision"],"booking":{"origin":"MINT","destination":"LARCH","party_size":2},"airports":[{"id":"MINT","name":"Mint Bay"},{"id":"LARCH","name":"Larch Point"}],"turns":[{"utterance":"Actually, by 17:30.","last_question":"arrival_deadline","gold":{"intent":"revise","decision":"none","changes":[{"slot":"arrival_deadline","operation":"set","value":"17:30","comparison":"inclusive","evidence":"17:30"}]}}]}
```

This import is a reviewed scripted language set, not an interactive booking benchmark. Split and provenance are fixed by
the loader; records do not enter training or validation.
