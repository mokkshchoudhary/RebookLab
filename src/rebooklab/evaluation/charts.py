"""Small static SVG charts for the report. Every chart has its numbers in a table next to it."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from markupsafe import Markup, escape

from rebooklab.contracts.experiment import MetricValue, PairedDifference, Reliability

_MISSING = Markup('<p class="missing">Not run.</p>')


def percent(value: float | None) -> str:
    return "not run" if value is None else f"{value * 100:.1f}%"


def points(row: PairedDifference) -> str:
    return "not run" if row.difference is None else f"{row.difference * 100:+.1f} points"


def interval(row: MetricValue | PairedDifference) -> str:
    if row.ci_low is None or row.ci_high is None:
        return "not available"
    return f"{row.ci_low * 100:.1f} to {row.ci_high * 100:.1f}"


def _svg(width: int, height: float, label: str, body: Iterable[str]) -> Markup:
    # The caller escapes every piece of text it puts into the body.
    opening = (
        f'<svg viewBox="0 0 {width} {height:.0f}" style="max-width:{width}px" role="img" aria-label="{escape(label)}">'
    )
    return Markup(opening + "".join(body) + "</svg>")


def _scale_limit(rows: Sequence[PairedDifference]) -> float:
    """The smallest round limit that holds every interval, so that the zero line stays in the middle."""
    reach = max(abs(x) for row in rows for x in (row.ci_low, row.ci_high, row.difference) if x is not None)
    return next((limit for limit in (0.02, 0.04, 0.1, 0.2, 0.4, 0.6, 0.8) if reach <= limit), 1.0)


def interval_chart(rows: Sequence[MetricValue] | Sequence[PairedDifference], label: str) -> Markup:
    """One dot with its 95 percent interval per row: rates from 0 to 100, differences around zero."""
    items: list[tuple[str, float, str, MetricValue | PairedDifference]] = []
    differences = [row for row in rows if isinstance(row, PairedDifference) and row.difference is not None]
    limit = _scale_limit(differences) if differences else 0.0
    for row in rows:
        if isinstance(row, PairedDifference):
            if row.difference is not None:
                scope = "" if row.policy == "mandatory" else f" ({row.policy})"
                name = f"{row.model_a} - {row.model_b}{scope}"
                items.append((name, row.difference, f"{row.difference * 100:+.1f}", row))
        elif row.value is not None:
            items.append((row.model_id, row.value, f"{row.value * 100:.1f}", row))
    if not items:
        return _MISSING
    low, high = (-limit, limit) if differences else (0.0, 1.0)
    left, right, step, top = 270, 620, 28, 8
    bottom = top + step * len(items)

    def x(value: float) -> float:
        return left + (value - low) / (high - low) * (right - left)

    body = []
    for tick in (low + (high - low) * i / 4 for i in range(5)):
        text = f"{tick * 100:+.0f}" if differences and tick else f"{tick * 100:.0f}"
        kind = "grid" if tick else "base"
        body.append(
            f'<line class="{kind}" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{bottom}"/>'
            f'<text class="tick" x="{x(tick):.1f}" y="{bottom + 16}" text-anchor="middle">{text}</text>'
        )
    for index, (name, value, shown, row) in enumerate(items):
        y = top + step * index + step // 2
        short = name if len(name) <= 42 else name[:41] + "…"
        body.append(
            f"<g><title>{escape(name)}: {shown}, 95% interval {interval(row)}</title>"
            f'<rect class="hit" x="0" y="{y - step // 2}" width="700" height="{step}"/>'
            f'<text x="{left - 12}" y="{y + 4}" text-anchor="end">{escape(short)}</text>'
        )
        if row.ci_low is not None and row.ci_high is not None:
            body.append(f'<line class="range" x1="{x(row.ci_low):.1f}" x2="{x(row.ci_high):.1f}" y1="{y}" y2="{y}"/>')
        body.append(
            f'<circle class="dot" cx="{x(value):.1f}" cy="{y}" r="5"/>'
            f'<text x="{right + 14}" y="{y + 4}">{shown}</text></g>'
        )
    return _svg(700, bottom + 24, label, body)


def _at(across: float, up: float) -> tuple[float, float]:
    return 34 + across * 170, 180 - up * 170


def _square(label: str, across: str, up: str, body: Iterable[str]) -> Markup:
    """The 0 to 100 percent frame shared by the three small plots."""
    frame = []
    for tick in (0.0, 0.5, 1.0):
        x, y = _at(tick, tick)
        frame.append(
            f'<line class="grid" x1="34" x2="204" y1="{y}" y2="{y}"/>'
            f'<text class="tick" x="29" y="{y + 4}" text-anchor="end">{tick * 100:.0f}</text>'
            f'<text class="tick" x="{x}" y="195" text-anchor="middle">{tick * 100:.0f}</text>'
        )
    frame.append(f'<text class="tick" x="119" y="211" text-anchor="middle">{escape(across)}</text>')
    return _svg(214, 216, f"{label}: {up} by {across}", [*frame, *body])


def _line(curve: Iterable[tuple[float, float]], series: str) -> str:
    coordinates = " ".join("{:.1f},{:.1f}".format(*_at(*point)) for point in curve)
    return f'<polyline class="line {series}" points="{coordinates}"/>'


def _mark(point: tuple[float, float], series: str, tip: str) -> str:
    x, y = _at(*point)
    return f'<circle class="mark {series}" cx="{x:.1f}" cy="{y:.1f}" r="4"><title>{escape(tip)}</title></circle>'


def _series(row: Reliability) -> str:
    return "s1" if row.calibrated else "s2"


def reliability_chart(rows: Sequence[Reliability]) -> Markup:
    body = ['<line class="ideal" x1="34" y1="180" x2="204" y2="10"/>']
    for row in rows:
        bins = [(b.mean_confidence, b.accuracy, b.count) for b in row.bins]
        known = [(c, a, n) for c, a, n in bins if c is not None and a is not None]
        body.append(_line([(c, a) for c, a, _ in known], _series(row)))
        body += [
            _mark((c, a), _series(row), f"Confidence {percent(c)}: {percent(a)} right, {n} turns") for c, a, n in known
        ]
    return _square(rows[0].model_id, "confidence", "share right", body)


def risk_chart(rows: Sequence[Reliability]) -> Markup:
    curves = [_line([(coverage, wrong) for _, coverage, wrong in row.risk_coverage], _series(row)) for row in rows]
    return _square(rows[0].model_id, "turns accepted", "share wrong", curves)


def curve_chart(model_id: str, epochs: Sequence[dict[str, Any]]) -> Markup:
    span = max(1, len(epochs) - 1)
    curve = [(index / span, float(epoch["validation_metric"])) for index, epoch in enumerate(epochs)]
    marks = [
        _mark(point, "s1", f"Epoch {epoch['epoch']}: {percent(point[1])}, training loss {epoch['train_loss']:.2f}")
        for point, epoch in zip(curve, epochs, strict=True)
    ]
    return _square(model_id, f"training, {len(epochs)} epochs", "validation turns right", [_line(curve, "s1"), *marks])
