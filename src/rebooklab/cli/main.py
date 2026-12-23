"""The rebooklab command line. Every command works offline inside this folder."""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROFILES = ("smoke", "full")
API = f"http://127.0.0.1:{os.environ.get('REBOOKLAB_API_PORT', '8200')}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rebooklab", description="Train and evaluate a rebooking agent locally.")
    parser.add_argument("--json", action="store_true", help="print the complete result as JSON")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(group: Any, name: str, run: Callable[[argparse.Namespace], Any], text: str) -> argparse.ArgumentParser:
        command: argparse.ArgumentParser = group.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        return command

    def profiled(command: argparse.ArgumentParser) -> argparse.ArgumentParser:
        command.add_argument("--profile", choices=PROFILES, required=True)
        return command

    add(commands, "doctor", _doctor_command, "check this machine")

    data = commands.add_parser("data", help="build and describe the synthetic data").add_subparsers(required=True)
    build = profiled(add(data, "build", _data_build, "generate a dataset from a seed"))
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--out", type=Path, help="default: artifacts/data/<profile>-<seed>")
    profiled(add(data, "card", _data_card, "write the dataset card next to the data"))
    add(data, "import-human", _data_import, "validate a file of human-written cases").add_argument("file", type=Path)

    train = profiled(add(commands, "train", _train, "train models; an interrupted run continues when repeated"))
    train.add_argument("--models", default="rules,linear,neural", help="comma separated; also: pretrained")
    train.add_argument("--seed", type=int, action="append", help="repeatable; default: the seeds of the profile")
    train.add_argument("--variant", default="main", help="main, no_history, no_counterfactual or size_matched")
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), help="default: the profile's device")

    evaluate = profiled(add(commands, "evaluate", _evaluate, "evaluate the models of a profile and store the run"))
    evaluate.add_argument("--split", choices=("validation", "test"), required=True)
    evaluate.add_argument("--locked", action="store_true", help="required for test: opens the held-out splits once")
    evaluate.add_argument("--reopen", metavar="REASON", help="open held-out splits again and record why")

    report = add(commands, "report", _report, "write the HTML report of a stored run")
    report.add_argument("--profile", choices=PROFILES, default="smoke")
    report.add_argument("--run", dest="run_id", help="default: the newest validation run of the profile")

    experiment = add(commands, "experiment", _experiment, "data, training, selection, locked evaluation and reports")
    experiment.add_argument("--config", type=Path, required=True)
    experiment.add_argument("--reopen", metavar="REASON", help="open held-out splits again and record why")

    replay = add(commands, "replay", _replay, "run a stored case again and compare it with the stored result")
    replay.add_argument("--run", dest="run_id", required=True)
    replay.add_argument("--case", required=True)
    replay.add_argument("--model", help="default: the model selected in that run")
    replay.add_argument("--policy", choices=("mandatory", "uncertainty", "button"), default="mandatory")

    predict = add(commands, "predict", _predict, "show what a trained model reads in one message")
    predict.add_argument("--model", required=True)
    predict.add_argument("--text", required=True)

    add(commands, "promote", _promote, "make a verified bundle the default of the service").add_argument(
        "--model", required=True
    )
    add(commands, "rollback", _rollback, "go back to the previously promoted bundle")
    models = commands.add_parser("models", help="trained bundles").add_subparsers(required=True)
    add(models, "list", _models, "list trained bundles")
    runs = commands.add_parser("runs", help="stored runs").add_subparsers(required=True)
    add(runs, "list", _runs, "list stored runs")

    demo = add(commands, "demo", _demo, "play the public demonstration with a real model")
    demo.add_argument("--scenario", default="last-two-seats")
    demo.add_argument("--model", default="default", help="default: the promoted bundle, or the rules")
    demo.add_argument("--api", default=API, help=f"service to use (default {API})")
    demo.add_argument("--local", action="store_true", help="use a fresh world in this process; adds the checker")
    demo.add_argument("--oracle", action="store_true", help="labelled diagnostic: meaning given, no model; local")

    verify = profiled(add(commands, "verify", _verify, "check data, bundles, stored results, checker and service"))
    verify.add_argument("--api", default=API)
    return parser


def _root() -> Path:
    root = Path.cwd().resolve()
    if not (root / "configs").is_dir() or not (root / "fixtures").is_dir():
        raise ValueError("run this from the RebookLab folder")
    return root


def _doctor(root: Path) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {
        "python": {
            "status": "PASS" if sys.version_info >= (3, 11) else "FAIL",
            "version": platform.python_version(),
            "required": True,
        },
        "lockfile": {"status": "PASS" if (root / "uv.lock").is_file() else "FAIL", "required": True},
        "torch": {"status": "PASS", "version": torch.__version__, "required": True},
        "cuda": {
            "status": "PASS" if torch.cuda.is_available() else "SKIP",
            "available": torch.cuda.is_available(),
            "required": False,
        },
        "disk": {
            "status": "PASS" if shutil.disk_usage(root).free > 512 * 1024**2 else "FAIL",
            "free_bytes": shutil.disk_usage(root).free,
            "required": True,
        },
        "ram": {"status": "PASS", "available_bytes": _ram_available(), "required": True},
        "docker": {"status": "PASS" if shutil.which("docker") and _docker_up() else "SKIP", "required": False},
        "ports": {
            str(port): {"status": "PASS" if _port_free(port) else "SKIP", "required": False}
            for port in (3200, 8200, 5644)
        },
        "artifacts": {
            "status": "PASS",
            "state": "present" if (root / "artifacts").exists() else "not created",
            "required": False,
        },
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result["cuda"].update(
            {"free_vram_bytes": free, "total_vram_bytes": total, "device": torch.cuda.get_device_name(0)}
        )
    return result


def _ram_available() -> int | None:
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong),
                    ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended", ctypes.c_ulonglong),
                ]

            value = MemoryStatus()
            value.length = ctypes.sizeof(value)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value))
            return int(value.avail)
        sysconf = getattr(os, "sysconf")  # noqa: B009
        pages = sysconf("SC_AVPHYS_PAGES")
        size = sysconf("SC_PAGE_SIZE")
        return int(pages * size)
    except (OSError, ValueError, AttributeError):
        return None


def _docker_up() -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _port_free(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _doctor_command(args: argparse.Namespace) -> Any:
    result = _doctor(_root())
    failed = [name for name, row in result.items() if row.get("required") and row["status"] == "FAIL"]
    return {**result, "failed": failed}


def _config(profile: str) -> Any:
    from rebooklab.experiments.orchestrate import Config

    return Config.load(_root() / "configs" / f"{profile}.yaml")


def _data_build(args: argparse.Namespace) -> Any:
    from rebooklab.data.generate import build_dataset
    from rebooklab.experiments.orchestrate import data_directory

    target = args.out or data_directory(_root(), args.profile, args.seed)
    manifest = build_dataset(args.profile, args.seed, target)
    if args.out is None:
        _publish_card(target)
        (_root() / "artifacts" / "locks").mkdir(exist_ok=True)  # the API container cannot start without the folder
    return {"data": str(target), "fingerprint": manifest["fingerprint"], "sizes": manifest["sizes"]}


def _data_card(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.orchestrate import data_directory

    folder = data_directory(_root(), args.profile)
    _publish_card(folder)
    return {"card": str(folder / "DATASET_CARD.md")}


def _publish_card(folder: Path) -> None:
    """The readable card stays with the data. The service may not read that folder, so it gets the counts alone."""
    from rebooklab.data.card import write_card

    write_card(folder / "manifest.json", folder / "DATASET_CARD.md")
    cards = _root() / "artifacts" / "cards"
    cards.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / "manifest.json", cards / f"{folder.name}.json")


def _data_import(args: argparse.Namespace) -> Any:
    from rebooklab.data.authored import import_human

    return {"valid_cases": len(import_human(args.file)), "source": str(args.file)}


def _train(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.models import ABLATIONS, Job, check_encoder, fit
    from rebooklab.experiments.orchestrate import data_directory, log

    root, config = _root(), _config(args.profile)
    if args.variant != "main" and (args.variant not in ABLATIONS or args.models != "neural"):
        raise ValueError(f"variants are {', '.join(ABLATIONS)}, for --models neural")
    data = data_directory(root, args.profile, config.data_seed)
    if not (data / "manifest.json").exists():
        raise ValueError(f"no data; run: rebooklab data build --profile {args.profile} --seed {config.data_seed}")
    trained = []
    for kind in args.models.split(","):
        if kind not in ("rules", "linear", "neural", "pretrained"):
            raise ValueError(f"unknown model {kind}")
        if kind == "pretrained":
            check_encoder()
        seeds = args.seed or (config.neural_seeds if kind == "neural" else config.neural_seeds[:1])
        for seed in seeds[:1] if kind == "rules" else seeds:
            job = Job(kind, 0 if kind == "rules" else seed, args.variant if kind == "neural" else "main")
            settings = config.settings(kind)
            trained.append(str(fit(root, data, args.profile, job, settings, args.device or config.device, log)))
    return {"bundles": trained}


def _evaluate(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.orchestrate import run_experiment

    if args.split == "test" and not args.locked:
        raise ValueError("the test splits open once, under the protocol in docs/evaluation-plan.md; add --locked")
    if args.split == "validation" and (args.locked or args.reopen):
        raise ValueError("--locked and --reopen belong to --split test")
    return run_experiment(
        _root(), _config(args.profile), reopen=args.reopen, validation_only=args.split == "validation"
    )


def _experiment(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.orchestrate import Config, run_experiment

    return run_experiment(_root(), Config.load(args.config), reopen=args.reopen)


def _report(args: argparse.Namespace) -> Any:
    from rebooklab.evaluation.report import render_report
    from rebooklab.experiments.verify import latest_run

    root = _root()
    folder = root / "artifacts" / "runs" / args.run_id if args.run_id else latest_run(root, args.profile)
    if folder is None or not (folder / "manifest.json").is_file():
        raise ValueError(f"no stored run; run: rebooklab evaluate --profile {args.profile} --split validation")
    return {"report": str(render_report(folder))}


def _replay(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.verify import replay_case

    result = replay_case(_root(), args.run_id, args.case, args.model, args.policy)
    return {**result, "failed": 0 if result["identical"] else 1}


def _predict(args: argparse.Namespace) -> Any:
    from rebooklab.contracts.dialogue import AirportName, BookingFacts, TurnInput
    from rebooklab.dialogue.state import initial_state
    from rebooklab.world.fixtures import load_seed

    world = load_seed("last-two-seats")
    booking = world.bookings[0]
    facts = BookingFacts(origin=booking.origin, destination=booking.destination, party_size=len(booking.passengers))
    turn = TurnInput(
        utterance=args.text,
        booking=facts,
        state=initial_state(facts),
        airports=tuple(AirportName(id=airport.id, name=airport.name) for airport in world.airports),
    )
    prediction = _predictor(args.model).predict(turn)
    return {
        "model": args.model,
        "confidence": round(prediction.confidence, 4),
        "calibrated": prediction.calibrated,
        **prediction.changeset.model_dump(mode="json", exclude_none=True),
    }


def _predictor(model: str) -> Any:
    from rebooklab.baselines.rules import RulesPredictor
    from rebooklab.models.registry import load_predictor

    root = _root()
    promoted = root / "artifacts" / "promoted.json"
    if model == "default":
        body = json.loads(promoted.read_text(encoding="utf-8")) if promoted.is_file() else {}
        model = body.get("model_id") or "rules"
    if model == "rules":
        return RulesPredictor()
    bundle = root / "artifacts" / "models" / Path(model).name
    if not (bundle / "manifest.json").is_file():
        raise ValueError(f"no trained bundle named {model}; see: rebooklab models list")
    return load_predictor(bundle)


def _promote(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.promote import promote

    return promote(_root() / "artifacts", args.model)


def _rollback(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.promote import rollback

    return rollback(_root() / "artifacts")


def _stored(folder: str, *names: str) -> list[dict[str, Any]]:
    paths = sorted((_root() / "artifacts" / folder).glob("*/manifest.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return [{name: row.get(name) for name in names} for row in rows]


def _models(args: argparse.Namespace) -> Any:
    names = ("model_id", "kind", "profile", "variant", "seed", "parameters", "size_bytes", "best_validation")
    return {"models": _stored("models", *names)}


def _runs(args: argparse.Namespace) -> Any:
    return {"runs": _stored("runs", "run_id", "kind", "profile", "created_at", "splits", "policies")}


def _demo(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.demo import play_api, play_local

    if args.oracle or args.local:
        return play_local(_root(), args.scenario, None if args.oracle else _predictor(args.model))
    return play_api(_root(), args.scenario, args.model, args.api)


def _verify(args: argparse.Namespace) -> Any:
    from rebooklab.experiments.verify import verify_release

    return verify_release(_root(), args.profile, args.api)


# --- Plain output ---------------------------------------------------------------------------------------------------


def _text(value: Any, depth: int = 0) -> list[str]:
    """Readable lines for any result: one 'name: value' per line, nested values indented."""
    pad = "  " * depth
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            name = str(key).replace("_", " ")
            if isinstance(item, (dict, list)) and item:
                lines += [f"{pad}{name}:", *_text(item, depth + 1)]
            elif item not in (None, [], {}):
                lines.append(f"{pad}{name}: {item}")
        return lines
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, dict) and set(item) == {"name", "status", "detail"}:
                lines.append(f"{pad}{item['status']:<5}{item['name']}  ({item['detail']})")
            elif isinstance(item, dict):
                first, *others = _text(item, depth + 1) or [""]
                lines += [f"{pad}- {first.strip()}", *others]
            else:
                lines.append(f"{pad}- {item}")
        return lines
    return [f"{pad}{value}"]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # the Windows console default cannot print every reply
    try:
        result = args.run(args)
    except (OSError, ValueError, RuntimeError) as problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, default=str) if args.json else "\n".join(_text(result)))
    return 1 if isinstance(result, dict) and result.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
