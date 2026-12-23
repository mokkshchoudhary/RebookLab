# Evidence index

Small results are in the repository under `artifacts/evidence/`. Weights, data, full runs and HTML reports are not: they
are made again with the commands at the end.

| What | Where | Made by |
| --- | --- | --- |
| Held-out run `full-locked-b630fc79`: manifest, all rates, paired differences, costs | [folder](../../artifacts/evidence/full-locked-b630fc79) | `evaluate --profile full --split test --locked` |
| Validation run `full-validation-f43000f5` and the choice of the model | [folder](../../artifacts/evidence/full-validation-f43000f5), [selection.json](../../artifacts/evidence/full-validation-f43000f5/selection.json) | `evaluate --profile full --split validation` |
| The record that the held-out data was opened once | [locks.json](../../artifacts/evidence/locks.json) | same |
| Checkpoint manifests: architecture, checksums, data, environment, training time | [models](../../artifacts/evidence/models) | `train` |
| Failed and solved conversations quoted in the report | [replays](../../artifacts/evidence/replays) | same run |
| Exploration made after the held-out data was opened | [explore-decoder.json](../../artifacts/evidence/explore-decoder.json) | `python scripts/explore_decoder.py` |
| Network learns 33 messages by heart, a test of the code only | [overfit.json](../../artifacts/evidence/overfit.json) | diagnostic |
| Demonstration with every model | [demo](../../artifacts/evidence/demo) | `demo --local --model …` |
| Screens, desktop and mobile | [screens](../../artifacts/evidence/screens) | `npm run e2e` with `REBOOKLAB_EVIDENCE` |
| Tour as a video, 45 seconds | [walkthrough.webm](../../artifacts/evidence/screens/walkthrough.webm) | same |
| HTML report with all failed cases | `artifacts/runs/full-locked-b630fc79/report.html`, or "Open the HTML report" on the Results page | `report --run full-locked-b630fc79` |
| Checks, dates and defects | [progress.md](../progress.md) | |

## Which statement rests on which file

| Statement | File and column |
| --- | --- |
| Rules 88.8 %, network 77.3 % on unseen wording | `full-locked-b630fc79/metrics.csv`, `valid_booking_rate`, split `test_challenge`, slice `all`; the network is the mean of three seeds |
| −11.5 points, −14.6 to −8.5 | `full-locked-b630fc79/differences.csv`, `neural` against `rules` |
| Fewer unapproved bookings than the rules | `metrics.csv`, `unauthorised_booking_rate` |
| Calibration error 1.4 and 16.4 % | `artifacts/runs/full-locked-b630fc79/metrics.json`, `reliability` |
| Unrelated conversations help more than pairs | `differences.csv`, `size_matched` against `no_counterfactual` |
| "Hard to tell right now" read as approval | `replays/neural-full-main-s29-mandatory-test_challenge-00257-p.json` |
| Size, memory, time | `costs.csv` |

## Make it again

```powershell
uv run rebooklab data build --profile full --seed 42
uv run rebooklab experiment --config configs/full.yaml
uv run rebooklab runs list                                          # the ids of your runs
uv run rebooklab replay --run <run id> --case test_challenge-00117-a
```

The data comes out identical, byte for byte. Trained weights can differ slightly between runs on a GPU, so another run
gets another id and slightly different rates.
