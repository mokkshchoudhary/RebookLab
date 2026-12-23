# Running and changing the deployment

## Start, stop, restart

```powershell
docker compose up --build -d --wait   # database, migrations, simulator, API, dashboard
docker compose ps
docker compose logs api --tail 50
docker compose stop                   # keeps the sandboxes
docker compose start
docker compose down                   # removes containers, keeps the volume
```

The dashboard is at <http://127.0.0.1:3200>, the API at <http://127.0.0.1:8200>. Nothing listens outside this machine.
The API mounts `artifacts/` read-only and hides `artifacts/data` and `artifacts/locks`, so it cannot read a label that is
not part of a finished run.

## Which model answers

A session names a model. `default` means the promoted bundle, or the rules when nothing is promoted.

```powershell
uv run rebooklab models list
uv run rebooklab promote --model neural-full-main-s17
docker compose restart api
uv run rebooklab demo --scenario last-two-seats
```

`promote` checks the checksum of every file of the bundle and writes `artifacts/promoted.json` in one step. The file keeps the
history, and

```powershell
uv run rebooklab rollback
docker compose restart api
```

returns to the bundle before it. A sandbox that is open during the change keeps the model it was started with.

## The full experiment

```powershell
uv run rebooklab data build --profile full --seed 42
uv run rebooklab experiment --config configs/full.yaml
```

It builds missing data, trains every model, chooses thresholds and the deployment model on validation data, opens the
held-out splits once and writes both reports. Repeat the command after an interruption: finished steps are found by the
hash of their inputs. The same in two steps, to look at validation first:

```powershell
uv run rebooklab evaluate --profile full --split validation
uv run rebooklab evaluate --profile full --split test --locked
```

Reports are in `artifacts/runs/<run>/report.html`. Runs are never overwritten.

## Checking a release

```powershell
uv run rebooklab verify --profile smoke
```

compares data and bundle checksums, repeats one stored conversation per kind of model in a new process without network
access, damages a finished booking in six ways to see that the checker notices, and asks the running service.

## Linux

The same commands work in a shell. `uv sync --locked` installs the CPU build of PyTorch there; training on a GPU needs
the CUDA index from `pyproject.toml` for that platform.
