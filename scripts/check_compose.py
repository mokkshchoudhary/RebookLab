"""Static release hardening checks for Compose and GitHub Actions files."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SHA = re.compile(r"^[0-9a-f]{40}$")


class ComposeLoader(yaml.SafeLoader):
    pass


ComposeLoader.add_constructor("!reset", lambda loader, node: loader.construct_sequence(node))
ComposeLoader.add_constructor("!override", lambda loader, node: loader.construct_sequence(node))


def check_compose() -> list[str]:
    compose = yaml.load((ROOT / "compose.yaml").read_text(encoding="utf-8"), Loader=ComposeLoader)
    errors: list[str] = []
    built_images = {service.get("image") for service in compose["services"].values() if service.get("build")}
    for name, service in compose["services"].items():
        image = service.get("image")
        if image and "@sha256:" not in image and image not in built_images:
            errors.append(f"{name}: image not pinned by digest")
        for port in service.get("ports", []):
            if not str(port).startswith("127.0.0.1:"):
                errors.append(f"{name}: published port is not loopback-only: {port}")
        if name not in {"migrate"} and not service.get("healthcheck"):
            errors.append(f"{name}: missing healthcheck")
    for dockerfile in (ROOT / "docker").glob("*.Dockerfile"):
        for line_number, line in enumerate(dockerfile.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().upper().startswith("FROM ") and "@sha256:" not in line:
                errors.append(f"{dockerfile.name}:{line_number}: base image is not pinned by digest")
    api_volumes = compose["services"]["api"].get("volumes", [])
    if not any(str(item).endswith(":/app/artifacts:ro") for item in api_volumes):
        errors.append("api: artifacts directory must be mounted read-only")
    hidden = " ".join(compose["services"]["api"].get("tmpfs", []))
    for path in ("/app/artifacts/data", "/app/artifacts/locks"):
        if path not in hidden:
            errors.append(f"api: {path} must be hidden by tmpfs")
    test_compose = yaml.load((ROOT / "compose.test.yaml").read_text(encoding="utf-8"), Loader=ComposeLoader)
    for name, service in test_compose["services"].items():
        for port in service.get("ports", []):
            if not str(port).startswith("127.0.0.1:"):
                errors.append(f"test {name}: published port is not loopback-only: {port}")
    if shutil.which("docker"):
        for args in (
            ["docker", "compose", "-f", "compose.yaml", "config", "--quiet"],
            ["docker", "compose", "-f", "compose.yaml", "-f", "compose.test.yaml", "config", "--quiet"],
        ):
            result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
            if result.returncode:
                errors.append(f"{' '.join(args)} failed: {result.stderr.strip()}")
    else:
        print("SKIP docker compose config: Docker is not installed")
    return errors


def check_actions() -> list[str]:
    errors: list[str] = []
    for workflow in (ROOT / ".github/workflows").glob("*.yml"):
        content = workflow.read_text(encoding="utf-8")
        for line_number, line in enumerate(content.splitlines(), 1):
            match = re.search(r"uses:\s*([^\s#]+)", line)
            if match and "@" in match.group(1):
                ref = match.group(1).rsplit("@", 1)[1]
                if not SHA.fullmatch(ref):
                    errors.append(f"{workflow.name}:{line_number}: action ref is not a full SHA")
    return errors


def main() -> int:
    errors = check_compose() + check_actions()
    if errors:
        print("\n".join(f"FAIL {error}" for error in errors))
        return 1
    print("Compose and workflow release checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
