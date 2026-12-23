from __future__ import annotations

import json
import logging
import re
import threading
from contextlib import suppress
from typing import Any

from rebooklab.baselines.rules import RulesPredictor
from rebooklab.contracts.api import ModelInfo
from rebooklab.serving.errors import ApiFault
from rebooklab.serving.settings import Settings

_ID = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
_LOG = logging.getLogger(__name__)


class ModelRegistry:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._stamp: tuple[object, ...] | None = None
        self._models: dict[str, ModelInfo] = {}
        self._known: dict[str, ModelInfo] = {}
        self._predictors: dict[str, Any] = {"rules": RulesPredictor()}
        self._lock = threading.RLock()

    def refresh(self) -> dict[str, ModelInfo]:
        root = self.settings.model_dir
        files = sorted(root.glob("*/manifest.json")) if root.is_dir() else []
        stamps: list[object] = []
        for path in files:
            try:
                stat = path.stat()
                stamps.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                stamps.append((str(path), None))
        try:
            promoted_stat = self.settings.promoted_file.stat()
            promoted_stamp: object = (promoted_stat.st_mtime_ns, promoted_stat.st_size)
        except OSError:
            promoted_stamp = None
        stamp = (*stamps, promoted_stamp)
        with self._lock:
            if stamp == self._stamp:
                return self._models
            models = {"rules": ModelInfo(model_id="rules", kind="rules")}
            for path in files:
                try:
                    body = json.loads(path.read_text(encoding="utf-8"))
                    model_id = str(body["model_id"])
                    kind = body["kind"]
                    if (
                        not _ID.fullmatch(model_id)
                        or model_id == "rules"
                        or kind not in {"rules", "linear", "neural", "pretrained"}
                    ):
                        continue
                    files = body.get("files", {})
                    models[model_id] = ModelInfo(
                        model_id=model_id,
                        kind=kind,
                        profile=body.get("profile"),
                        checksum=files.get("weights.safetensors") or next(iter(files.values()), None),
                        parameters=body.get("parameters"),
                        size_bytes=body.get("size_bytes"),
                        calibrated=(path.parent / "calibration.json").is_file(),
                    )
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            promoted = None
            with suppress(OSError, ValueError, AttributeError):
                promoted = json.loads(self.settings.promoted_file.read_text(encoding="utf-8")).get("model_id")
            if promoted in models:
                models[promoted] = models[promoted].model_copy(update={"promoted": True})
            self._models, self._stamp = models, stamp
            self._known.update(models)
            return models

    def get(self, model_id: str) -> ModelInfo | None:
        return self.refresh().get(model_id)

    def session_info(self, model_id: str) -> ModelInfo:
        self.refresh()
        info = self._known.get(model_id)
        if info is None:
            raise ApiFault("model_not_found", f"Unknown model: {model_id}", 404)
        return info

    def load(self, model_id: str) -> Any:
        if model_id == "rules":
            return self._predictors["rules"]
        if self.get(model_id) is None:
            raise ApiFault("model_not_found", f"Unknown model: {model_id}", 404)
        root = self.settings.model_dir.resolve()
        folder = (root / model_id).resolve()
        if root not in folder.parents:
            raise ApiFault("not_found", "Model not found.", 404)
        with self._lock:
            if model_id not in self._predictors:
                try:
                    from rebooklab.models.registry import load_predictor

                    self._predictors[model_id] = load_predictor(folder, device="cpu")
                except Exception as exc:
                    _LOG.error("Model bundle %s failed to load: %s", model_id, exc)
                    raise ApiFault("model_unavailable", f"Model {model_id} is unavailable.", 503) from exc
            return self._predictors[model_id]
