from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class ComposeLoader(yaml.SafeLoader):
    pass


ComposeLoader.add_constructor("!reset", lambda loader, node: loader.construct_sequence(node))
ComposeLoader.add_constructor("!override", lambda loader, node: loader.construct_sequence(node))


def test_compose_ports_and_artifact_visibility() -> None:
    config = yaml.load((ROOT / "compose.yaml").read_text(encoding="utf-8"), Loader=ComposeLoader)
    services = config["services"]
    built_images = {service.get("image") for service in services.values() if service.get("build")}
    for name, service in services.items():
        image = service.get("image")
        assert not image or "@sha256:" in image or image in built_images, name
        for published in service.get("ports", []):
            assert str(published).startswith("127.0.0.1:"), name
        if name != "migrate":
            assert "healthcheck" in service, name
    assert "@sha256:" in services["db"]["image"]
    assert any(str(item).endswith(":/app/artifacts:ro") for item in services["api"]["volumes"])
    tmpfs = " ".join(services["api"]["tmpfs"])
    assert "/app/artifacts/data" in tmpfs
    assert "/app/artifacts/locks" in tmpfs
    test_config = yaml.load((ROOT / "compose.test.yaml").read_text(encoding="utf-8"), Loader=ComposeLoader)
    for service in test_config["services"].values():
        assert all(str(port).startswith("127.0.0.1:") for port in service.get("ports", []))
    assert test_config["services"]["db"]["volumes"] == []


def test_ci_actions_use_full_commit_shas() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    for line in workflow.splitlines():
        if "uses:" in line:
            ref = line.split("uses:", 1)[1].split("#", 1)[0].strip().rsplit("@", 1)[-1]
            assert len(ref) == 40 and all(char in "0123456789abcdef" for char in ref)


def test_dockerfile_base_images_are_pinned() -> None:
    for dockerfile in (ROOT / "docker").glob("*.Dockerfile"):
        for line in dockerfile.read_text(encoding="utf-8").splitlines():
            if line.strip().upper().startswith("FROM "):
                assert "@sha256:" in line, f"{dockerfile.name}: {line}"


def test_compose_config_parses_when_docker_available() -> None:
    if shutil.which("docker") is None:
        import pytest

        pytest.skip("Docker is not installed; Compose parsing could not be run")
    for files in (("compose.yaml",), ("compose.yaml", "compose.test.yaml")):
        command = ["docker", "compose"]
        for filename in files:
            command.extend(("-f", filename))
        command.extend(("config", "--quiet"))
        completed = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
