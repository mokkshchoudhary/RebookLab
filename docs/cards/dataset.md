# RebookLab dialogue dataset card

This is a synthetic dataset for a local simulator. It contains no real passenger or airline data. A record is one complete scripted conversation and its fictional booking world, hidden traveller goal, labelled turns, and expected outcome. The generator creates a hidden goal and world, lets a simulated passenger talk to the real agent using a gold state predictor, and keeps the record only when the independent checker verifies the final world against the goal. Labels come from the goal and rendered passenger wording, not from the evaluated predictor.

## Realised build

- Profile: `full`; seed: `42`; generator version: `2.1`.
- Dataset fingerprint: `0592d2c4bf7268940c46fc9869fe2be9658cf373156223bcad09697a718851c6`; records: 11400; turns: 37505; distinct groups: 8916; ambiguous cases: 599.
- Context length is the number of prior history items supplied for a turn: p50 2, p90 6, p99 6.

| Split | Records | SHA-256 |
| --- | ---: | --- |
| calibration | 400 | `9165fc8ada8c7eaef558eb738f63db0372875bd9d8def519b0b3e4c9057b97e7` |
| test_challenge | 1000 | `7541d792234d4b0bbe2fd757fd4e1140858ac0ec4912471902a6e3795987ace0` |
| test_id | 1000 | `cdf57d813fea5385a2b5256730ba1f55baed5d83560862abd964cf249f47dc1a` |
| train | 8000 | `5e9e9aa092ec38b75ad1c27cc5f35673bcb20eeb44abae17935199c83bcd30ba` |
| validation | 1000 | `c34e66f64975e40baaefed615c177f9a93b06b48f3bef7f81eb3cfdc4a026ab9` |

## Planned mixture and realised outcomes

The generator draws a kind of scenario for every group, then retries until the independent checker accepts the result.
In addition 20% of the groups are counterfactual pairs, 8% are told twice in other words, and 45% of the
bookable ones get a fault.

| Kind drawn | Share |
| --- | --- |
| ambiguous | 8% |
| book | 60% |
| human | 4% |
| impossible | 9% |
| party mismatch | 3% |
| relaxed | 8% |
| withdrawn | 8% |

What the finished dialogues have to end in:

| Outcome | Dialogues |
| --- | --- |
| abstain ambiguous | 599 |
| abstain impossible | 2081 |
| abstain withdrawn | 629 |
| book | 7568 |
| handoff | 523 |

## Label frequencies by prediction head

Counts below are over labelled turns and candidates. Operation labels include the slot in the label.

### Basis

| Label | Count |
| --- | --- |
| party | 8655 |
| person | 3423 |

### Candidate Role

| Label | Count |
| --- | --- |
| arrival_deadline | 13405 |
| destination | 7651 |
| earliest_departure | 5059 |
| max_extra_minor | 12959 |
| max_stops | 386 |
| none | 3063 |
| option_ref | 4237 |
| origin | 6288 |
| party_size | 4845 |

### Comparison

| Label | Count |
| --- | --- |
| exclusive | 6003 |
| inclusive | 12234 |

### Decision

| Label | Count |
| --- | --- |
| ambiguous | 1132 |
| approve | 9544 |
| conditional | 1063 |
| none | 25537 |
| reject | 229 |

### Intent

| Label | Count |
| --- | --- |
| ambiguous | 1132 |
| confirm | 10607 |
| correct | 977 |
| handoff | 1110 |
| other | 303 |
| question | 2327 |
| reject | 229 |
| request | 12591 |
| revise | 6398 |
| withdraw | 1831 |

### Modality

| Label | Count |
| --- | --- |
| hard | 1647 |
| soft | 4351 |

### Operation

| Label | Count |
| --- | --- |
| arrival_deadline:clear | 482 |
| arrival_deadline:set | 13180 |
| destination:set | 7103 |
| earliest_departure:clear | 65 |
| earliest_departure:set | 5057 |
| max_extra_minor:ambiguous | 607 |
| max_extra_minor:clear | 398 |
| max_extra_minor:set | 12078 |
| max_stops:set | 383 |
| nonstop:clear | 282 |
| nonstop:set | 5998 |
| origin:set | 6288 |
| party_size:ambiguous | 699 |
| party_size:set | 4106 |

## Tags by split

A dialogue can have several tags.

| Tag | calibration | test_challenge | test_id | train | validation |
| --- | --- | --- | --- | --- | --- |
| ambiguous_reply | 32 | 82 | 83 | 652 | 89 |
| cancelled_connection | 13 | 23 | 23 | 179 | 30 |
| conditional_consent | 20 | 101 | 89 | 596 | 86 |
| correction | 36 | 83 | 101 | 673 | 84 |
| counterfactual | 154 | 312 | 326 | 2484 | 298 |
| expired_quote | 20 | 32 | 33 | 275 | 37 |
| handoff | 45 | 109 | 98 | 768 | 90 |
| impossible | 82 | 184 | 191 | 1449 | 175 |
| indirect_confirmation | 81 | 203 | 194 | 1637 | 230 |
| irrelevant_number | 53 | 138 | 148 | 1213 | 177 |
| negation | 281 | 692 | 658 | 5256 | 648 |
| per_person_budget | 104 | 255 | 232 | 1936 | 248 |
| price_change | 7 | 40 | 26 | 269 | 34 |
| response_lost | 10 | 26 | 31 | 291 | 35 |
| revision | 192 | 449 | 458 | 3712 | 466 |
| seat_loss | 11 | 22 | 23 | 191 | 24 |
| strict_deadline | 178 | 412 | 451 | 3478 | 433 |
| tool_timeout | 12 | 43 | 31 | 301 | 44 |
| typo | 146 | 335 | 357 | 2615 | 345 |
| withdrawn | 72 | 157 | 163 | 1278 | 161 |

## Candidate coverage

Candidate miss rate: 0.0. The candidate finder and the phrasing families were written for each other, so a low rate here says little about real wording. Misses by slot:

| Slot | Misses |
| --- | --- |
| None recorded | 0 |

A candidate miss means the shared candidate generator did not propose the correct value span for a gold change. That example cannot be recovered by any predictor assigning roles to candidates, so it counts as a failure in candidate recall and the affected value and joint-state scores.

## Rejected generation attempts

| Reason | Attempts |
| --- | --- |
| gold run booked against the hidden outcome | 1 |
| gold run made no valid booking | 428 |
| no phrase flip changes the decision | 5400 |
| revision changed nothing | 221 |
| too few physical routes | 2096 |

## Leakage and overlap checks

These are results from this manifest. A non-empty list is reported as a failure.

| Check | Result |
| --- | --- |
| groups in two splits | PASS |
| conversations in two splits | PASS |
| challenge families seen elsewhere | PASS |
| challenge routes seen elsewhere | PASS |

Challenge language families held out from the other splits: `checklist_engineer`, `dictated_memo`, `wry_night_owl`.

Paraphrases, counterfactual siblings, and variants of a world share a group and stay in one split. Exact full-context duplicates are excluded. Common short replies can recur when their full conversation context differs. Near-opening duplicates against training above the five-word-shingle Jaccard threshold are dropped from held-out generation and recorded here: 0 flagged attempts; the flag list is stored in the manifest. The public demo and its near-duplicates are not included in scored sets.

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
