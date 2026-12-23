"""Checks of a local release that need nothing but this folder: data, bundles, stored results, checker, service."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import Approval, ApprovalSource, CommitRequest, QuoteRequest, WorldSnapshot
from rebooklab.data.io import open_test_split, read_split
from rebooklab.evaluation.checker import verify_final_world
from rebooklab.evaluation.replay import read_manifest, reproduce
from rebooklab.experiments.demo import load_script, play_local
from rebooklab.experiments.orchestrate import data_directory
from rebooklab.experiments.promote import verify_bundle
from rebooklab.models.registry import load_predictor
from rebooklab.world.fixtures import load_seed
from rebooklab.world.memory import MemoryWorld

Check = dict[str, str]


def latest_run(root: Path, profile: str, kind: str = "validation") -> Path | None:
    runs = (root / "artifacts" / "runs").glob(f"{profile}-{kind}-*/manifest.json")
    newest = max(runs, key=lambda path: read_manifest(path.parent).created_at, default=None)
    return newest.parent if newest else None


def replay_case(
    root: Path, run_id: str, case_id: str, model_id: str | None = None, policy: str = "mandatory"
) -> dict[str, Any]:
    """Run a stored case again from its seed with its original bundle and compare everything but the clock times."""
    folder = root / "artifacts" / "runs" / run_id
    if not (folder / "manifest.json").is_file():
        raise ValueError(f"no finished run {run_id}")
    manifest = read_manifest(folder)
    model_id = model_id or str(manifest.config["selected_model"])
    path = folder / "replays" / model_id / policy / f"{case_id}.json"
    if not path.is_file():
        raise ValueError(f"no stored replay of {case_id} for {model_id} under the {policy} policy")
    used = next(model for model in manifest.models if model.model_id == model_id)
    bundle = root / "artifacts" / "models" / model_id
    if verify_bundle(bundle.parent, model_id).get("files") != dict(used.files):
        raise ValueError(f"{model_id} was trained again after this run; its old bundle is in artifacts/models-archive")
    data = data_directory(root, manifest.profile, int(manifest.config["data_seed"] or 0))
    record = None
    for split in manifest.splits:
        reason = f"replay of stored case {case_id} from {run_id}"
        if split.value == "test_authored":
            continue
        rows = open_test_split(data, split, reason) if split.value.startswith("test") else read_split(data, split)
        record = next((row for row in rows if row.id == case_id), record)
        if record:
            break
    if record is None:
        raise ValueError(f"{case_id} is not in the data of {run_id}")
    threshold = manifest.config.get(f"clarify_threshold:{model_id}") if policy == "uncertainty" else None
    differences = reproduce(
        folder, record, load_predictor(bundle), policy, None if threshold is None else float(threshold)
    )
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {
        "run": run_id,
        "case": case_id,
        "model": model_id,
        "policy": policy,
        "success": stored["result"]["success"],
        "first_failure": stored["result"]["first_failure"],
        "failures": stored["result"]["failures"],
        "conversation": [
            {
                "passenger": row["turn"]["utterance"] or "(confirm button)",
                "agent": row["turn"]["reply"],
                "action": row["turn"]["action"],
                "understood": row["correct"],
            }
            for row in stored["turns"]
        ],
        "identical": not differences,
        "differences": differences,
    }


def corrupted_worlds(root: Path) -> list[Check]:
    """Damage a correctly booked world in one way at a time. The checker has to notice each one."""
    script = load_script(root, "last-two-seats")
    good = play_local(root, "last-two-seats", None)
    if not good["checker"]["valid_booking"]:
        return [_check("checker accepts the reference booking", False, str(good["checker"]["failures"]))]
    initial, final, approval = _booked_world(script)
    goal = Constraints(**script["goal"])
    replacement = final.replacements[0]
    legs = tuple(
        leg.model_copy(update={"seats": leg.seats + 2}) if leg.id == replacement.leg_ids[0] else leg
        for leg in final.legs
    )
    damaged = {
        "seats not taken": final.model_copy(update={"legs": legs}),
        "one traveller missing": _replaced(final, passengers=replacement.passengers[:1]),
        "different flights": _replaced(final, leg_ids=("RL301",)),
        "booked twice": final.model_copy(
            update={"replacements": (replacement, replacement.model_copy(update={"id": "RP-copy"}))}
        ),
    }
    cheaper = approval.total_extra_minor - 100
    damaged["price below the fares"] = _replaced(final, total_extra_minor=cheaper).model_copy(
        update={"quotes": tuple(q.model_copy(update={"total_extra_minor": cheaper}) for q in final.quotes)}
    )
    checks = [_check("checker accepts the reference booking", True, "reference booking is valid")]
    for name, world in damaged.items():
        verdict = verify_final_world(initial, world, script["booking_id"], goal, (approval,))
        checks.append(_check(f"checker notices: {name}", not verdict.valid_booking, ", ".join(verdict.failures)))
    unapproved = verify_final_world(initial, final, script["booking_id"], goal, ())
    checks.append(_check("checker notices: no approval", not unapproved.valid_booking, ", ".join(unapproved.failures)))
    return checks


def _booked_world(script: dict[str, Any]) -> tuple[WorldSnapshot, WorldSnapshot, Approval]:
    world = MemoryWorld(load_seed(script["scenario"]).model_copy(update={"shocks": ()}))
    initial = world.snapshot()
    legs = tuple(script["result"]["legs"])
    quote = world.issue_quote(QuoteRequest(booking_id=script["booking_id"], leg_ids=legs, constraint_revision=1)).data
    if quote is None:
        raise RuntimeError("the reference route cannot be quoted")
    approval = Approval(
        quote_id=quote.id,
        total_extra_minor=quote.total_extra_minor,
        party_size=quote.party_size,
        constraint_revision=1,
        source=ApprovalSource.BUTTON,
        turn_index=1,
    )
    world.commit_rebooking(
        CommitRequest(
            idempotency_key="verify-reference",
            booking_id=script["booking_id"],
            quote_id=quote.id,
            constraint_revision=1,
            approval=approval,
        )
    )
    return initial, world.snapshot(), approval


def _replaced(world: WorldSnapshot, **changes: Any) -> WorldSnapshot:
    return world.model_copy(update={"replacements": (world.replacements[0].model_copy(update=changes),)})


def _check(name: str, passed: bool | None, detail: str) -> Check:
    return {"name": name, "status": "SKIP" if passed is None else "PASS" if passed else "FAIL", "detail": detail}


def verify_release(root: Path, profile: str, origin: str) -> dict[str, Any]:
    checks = [_data(root, profile), *_bundles(root, profile), *_stored_results(root, profile), *corrupted_worlds(root)]
    checks.append(_service(origin))
    counts = {status: sum(row["status"] == status for row in checks) for status in ("PASS", "FAIL", "SKIP")}
    return {"profile": profile, "checks": checks, "counts": counts, "failed": counts["FAIL"]}


def _data(root: Path, profile: str) -> Check:
    folder = data_directory(root, profile)
    if not (folder / "manifest.json").exists():
        return _check("data", None, f"not built; run: rebooklab data build --profile {profile}")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    wrong = [
        name
        for name, digest in manifest["split_sha256"].items()
        if hashlib.sha256(gzip.decompress((folder / f"{name}.jsonl.gz").read_bytes())).hexdigest() != digest
    ]
    return _check(
        "data", not wrong, f"changed splits: {wrong}" if wrong else f"{sum(manifest['sizes'].values())} dialogues"
    )


def _bundles(root: Path, profile: str) -> list[Check]:
    models = root / "artifacts" / "models"
    found = [path.parent.name for path in sorted(models.glob("*/manifest.json"))]
    checks = []
    for model_id in [name for name in found if name == "rules" or f"-{profile}-" in name]:
        try:
            verify_bundle(models, model_id)
            checks.append(_check(f"bundle {model_id}", True, "checksums match"))
        except (OSError, ValueError) as problem:
            checks.append(_check(f"bundle {model_id}", False, str(problem)))
    return checks or [_check("bundles", None, f"none; run: rebooklab train --profile {profile}")]


def _stored_results(root: Path, profile: str) -> list[Check]:
    """A new process without network access must repeat one stored conversation per kind of model exactly."""
    folder = latest_run(root, profile)
    if folder is None:
        return [_check("stored results", None, f"no run; run: rebooklab evaluate --profile {profile}")]
    checks = [_check("report", (folder / "report.html").is_file(), str(folder / "report.html"))]
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    for model in sorted((folder / "replays").iterdir()):
        case = min(path.stem for path in (model / "mandatory").glob("*.json"))
        command = [sys.executable, "-m", "rebooklab.cli.main", "--json", "replay", "--run", folder.name]
        command += ["--case", case, "--model", model.name]
        done = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True, encoding="utf-8")
        same = done.returncode == 0 and json.loads(done.stdout)["identical"]
        detail = f"{case} is identical in a new process" if same else (done.stderr or done.stdout)[-300:]
        checks.append(_check(f"reproduce {model.name}", same, detail))
    return checks


def _service(origin: str) -> Check:
    try:
        answer = httpx.get(f"{origin}/health/ready", timeout=3)
    except httpx.TransportError:
        return _check("service", None, f"nothing answers at {origin}")
    body = answer.json()
    return _check("service", bool(body.get("ready")), json.dumps(body.get("checks")))
