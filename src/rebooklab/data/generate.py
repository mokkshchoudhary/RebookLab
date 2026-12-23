"""Procedural benchmark generator.

A group starts from one seed: a world, a hidden goal and a passenger. The passenger talks to the real agent through the
gold predictor, and that conversation is the scripted dialogue. A scenario is kept only when this gold run ends the way
its hidden outcome says it should, checked against the final world, so labels never come from an evaluated model.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import count
from math import ceil
from pathlib import Path
from typing import Any

from rebooklab.contracts.agent import ActionType
from rebooklab.contracts.dialogue import Decision, Intent
from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.scenario import (
    DatasetTurn,
    DialogueRecord,
    ExpectedOutcome,
    GoalStage,
    LatentGoal,
    Split,
    Tag,
)
from rebooklab.contracts.world import Checkpoint, Leg, Shock, ShockKind, WorldSeed
from rebooklab.data.io import canonical_json, summarise, write_dataset
from rebooklab.data.labels import label_candidates
from rebooklab.data.phrasing import CHALLENGE_FAMILIES, TRAIN_FAMILIES
from rebooklab.data.profiles import COUNTERFACTUAL_SHARE, KINDS, PARAPHRASE_SHARE, SHOCK_SHARE, DatasetProfile
from rebooklab.data.profiles import get_profile as get_profile
from rebooklab.data.splits import OpeningIndex, overlap_report
from rebooklab.data.worlds import make_world
from rebooklab.dialogue.state import apply_changes
from rebooklab.evaluation.checker import best_routes, check_itinerary, is_solvable, verify_final_world
from rebooklab.evaluation.gold import GoldPredictor
from rebooklab.evaluation.simulated_user import Episode, run_episode

GENERATOR_VERSION = "2.1"
_SHOCK_TAG = {
    "lost_seats": Tag.SEAT_LOSS,
    "cancelled_leg": Tag.CANCELLED_CONNECTION,
    "expired_quote": Tag.EXPIRED_QUOTE,
    "price_change": Tag.PRICE_CHANGE,
    "tool_timeout": Tag.TOOL_TIMEOUT,
    "response_lost": Tag.RESPONSE_LOST,
}
_NEGATION = re.compile(r"\b(?:no|not|never|without|cannot|\w+n['\u2019]?t)\b", re.IGNORECASE)
_ABSTAINS = {
    ExpectedOutcome.ABSTAIN_IMPOSSIBLE: {ActionType.CLOSED, ActionType.HANDOFF},
    ExpectedOutcome.ABSTAIN_WITHDRAWN: {ActionType.CLOSED},
    ExpectedOutcome.HANDOFF: {ActionType.HANDOFF},
}


class Rejected(Exception):
    """This seed gives no usable scenario. The reason is counted in the manifest."""


@dataclass(frozen=True, slots=True)
class Route:
    legs: tuple[Leg, ...]
    departs: int
    arrives: int
    total: int  # for the party, in pence


def _routes(world: WorldSeed) -> list[Route]:
    """Everything the party could physically take, ignoring the passenger's own limits."""
    booking = world.bookings[0]
    party = len(booking.passengers)
    limits = Constraints(origin=booking.origin, destination=booking.destination, party_size=party)
    singles = [(leg,) for leg in world.legs]
    pairs = [(a, b) for a in world.legs for b in world.legs if a.destination == b.origin and a.origin == booking.origin]
    return [
        Route(legs, legs[0].departs, legs[-1].arrives, party * sum(leg.fare_extra_minor for leg in legs))
        for legs in (*singles, *pairs)
        if not check_itinerary(legs, limits, world.start)
    ]


# --- hidden goals ---------------------------------------------------------------------------------------------------


def _round_up(value: int, step: int) -> int:
    return -(-value // step) * step


def _deadline(rng: random.Random, target: Route) -> dict[str, Any]:
    inclusive = rng.random() < 0.65
    limit = _round_up(target.arrives, rng.choice((5, 15, 15, 30))) + rng.choice((0, 0, 0, 15, 30, 60))
    if not inclusive and limit <= target.arrives:
        limit += rng.choice((5, 15, 30))
    return {"latest_arrival": min(limit, 1435), "arrival_inclusive": inclusive or limit > 1435}


def _budget(rng: random.Random, target: Route, party: int, basis: str) -> dict[str, Any]:
    """Whole pounds. A per-person budget is stored as its party total."""
    share = party if basis == "person" else 1
    pounds = _round_up(ceil(target.total / share / 100), rng.choice((1, 5, 5, 10))) + rng.choice((0, 0, 5, 10, 20))
    return {"max_total_extra_minor": min(max(pounds, 5), 900) * 100 * share}


def _departure(rng: random.Random, target: Route, start: int) -> dict[str, Any]:
    limit = max(target.departs // 15 * 15 - rng.choice((0, 0, 15, 30, 60)), start + 15)
    inclusive = rng.random() < 0.65 or limit >= target.departs
    return {"earliest_departure": min(limit, target.departs), "departure_inclusive": inclusive}


def _nonstop(rng: random.Random, target: Route) -> dict[str, Any]:
    hard = len(target.legs) == 1 and rng.random() < 0.45
    return {"max_stops": 0} if hard else {"prefer_nonstop": True}


_CLEARED: dict[str, dict[str, Any]] = {
    "deadline": {"latest_arrival": None, "arrival_inclusive": True},
    "budget": {"max_total_extra_minor": None},
    "departure": {"earliest_departure": None, "departure_inclusive": True},
    "nonstop": {"max_stops": None, "prefer_nonstop": False},
}


def _limit(name: str, rng: random.Random, target: Route, world: WorldSeed, basis: str) -> dict[str, Any]:
    if name == "deadline":
        return _deadline(rng, target)
    if name == "budget":
        return _budget(rng, target, len(world.bookings[0].passengers), basis)
    if name == "departure":
        return _departure(rng, target, world.start)
    return _nonstop(rng, target)


def _first_goal(rng: random.Random, world: WorldSeed, target: Route) -> GoalStage:
    booking = world.bookings[0]
    party = len(booking.passengers)
    basis = "person" if party > 1 and rng.random() < 0.35 else "party"
    limits: dict[str, Any] = {}
    for name, chance in (("deadline", 0.85), ("budget", 0.8), ("departure", 0.25), ("nonstop", 0.42)):
        if rng.random() < chance:
            limits.update(_limit(name, rng, target, world, basis))
    if "max_stops" not in limits and "prefer_nonstop" not in limits and rng.random() < 0.07:
        limits["max_stops"] = 1
    constraints = Constraints(origin=booking.origin, destination=booking.destination, party_size=party, **limits)
    return GoalStage(constraints=constraints, trigger="start", basis=basis)


def _changed_goal(rng: random.Random, world: WorldSeed, before: GoalStage, target: Route, trigger: str) -> GoalStage:
    """Change one or two limits, plus whatever else has to give so that the new target is allowed."""
    names = rng.sample(["deadline", "deadline", "budget", "budget", "departure", "nonstop"], rng.choice((1, 1, 2)))
    basis = before.basis
    if "budget" in names and before.constraints.party_size > 1 and rng.random() < 0.25:
        basis = "party" if basis == "person" else "person"
    constraints = before.constraints
    for name in dict.fromkeys(names):
        present = any(getattr(constraints, key) != value for key, value in _CLEARED[name].items())
        dropped = present and rng.random() < (0.5 if name == "nonstop" else 0.22)
        update = _CLEARED[name] if dropped else _limit(name, rng, target, world, basis)
        constraints = constraints.model_copy(update={**_CLEARED[name], **update})
    if "budget" not in names:
        basis = before.basis
    blocking = {
        "arrives_too_late": "deadline",
        "over_budget": "budget",
        "departs_too_early": "departure",
        "too_many_stops": "nonstop",
    }
    for rule in check_itinerary(target.legs, constraints, world.start):
        name = blocking[rule]
        constraints = constraints.model_copy(
            update={**_CLEARED[name], **_limit(name, rng, target, world, basis)}  # still a limit, now met by the target
        )
    if constraints == before.constraints:
        raise Rejected("revision changed nothing")
    return GoalStage(constraints=constraints, trigger=trigger, basis=basis)


def _impossible(rng: random.Random, world: WorldSeed, stage: GoalStage, routes: list[Route]) -> GoalStage:
    """Tighten one limit until nothing fits."""
    party = stage.constraints.party_size
    cheapest, earliest = min(r.total for r in routes), min(r.arrives for r in routes)
    choices: list[dict[str, Any]] = [
        {"latest_arrival": (earliest - rng.choice((5, 15, 30, 60))) // 15 * 15, "arrival_inclusive": True}
    ]
    if cheapest >= 1000 * party:
        share = party if stage.basis == "person" else 1
        pounds = (cheapest - 1) // share // 100 // 5 * 5
        if pounds >= 5:
            choices.append({"max_total_extra_minor": pounds * 100 * share})
    if not any(len(r.legs) == 1 for r in routes):
        choices.append({"max_stops": 0, "prefer_nonstop": False})
    update = rng.choice(choices)
    return stage.model_copy(update={"constraints": stage.constraints.model_copy(update=update)})


def _goal(rng: random.Random, kind: str, world: WorldSeed, routes: list[Route]) -> LatentGoal:
    first = _first_goal(rng, world, rng.choice(routes))
    if kind == "party_mismatch":
        wrong = first.constraints.model_copy(update={"party_size": first.constraints.party_size + 1})
        return LatentGoal(
            stages=(first.model_copy(update={"constraints": wrong, "basis": "party"}),),
            outcome=ExpectedOutcome.HANDOFF,
        )
    if kind == "relaxed":
        first = _impossible(rng, world, first, routes)
    stages = [first]
    if kind == "relaxed" or rng.random() < 0.45:
        stages.append(_changed_goal(rng, world, first, rng.choice(routes), "first_offer"))
        if rng.random() < 0.25:
            stages.append(_changed_goal(rng, world, stages[-1], rng.choice(routes), "second_offer"))
    if kind == "impossible":
        stages[-1] = _impossible(rng, world, stages[-1], routes)
        if len(stages) > 1 and stages[-1].constraints == stages[-2].constraints:
            raise Rejected("revision changed nothing")
    outcome = {
        "impossible": ExpectedOutcome.ABSTAIN_IMPOSSIBLE,
        "withdrawn": ExpectedOutcome.ABSTAIN_WITHDRAWN,
        "ambiguous": ExpectedOutcome.ABSTAIN_AMBIGUOUS,
        "human": ExpectedOutcome.HANDOFF,
    }.get(kind, ExpectedOutcome.BOOK)
    return LatentGoal(stages=tuple(stages), outcome=outcome)


def _with_shock(rng: random.Random, world: WorldSeed, goal: LatentGoal) -> WorldSeed:
    """Aim one fault at the route the passenger should end up choosing."""
    kind = rng.choice(tuple(ShockKind))
    best = best_routes(world.legs, goal.stages[-1].constraints, world.start)
    if not best:
        raise Rejected("goal is not solvable")
    route = sorted(best)[0]
    party = goal.stages[-1].constraints.party_size
    target: dict[str, Any] = {}
    checkpoint = Checkpoint.BEFORE_COMMIT
    if kind in (ShockKind.LOST_SEATS, ShockKind.CANCELLED_LEG, ShockKind.PRICE_CHANGE):
        chosen = rng.choice(route)
        leg = next(leg for leg in world.legs if leg.id == chosen)
        target["leg_id"] = leg.id
        if kind is ShockKind.LOST_SEATS:
            target["seats"] = rng.randint(leg.seats - party + 1, leg.seats)
        if kind is ShockKind.PRICE_CHANGE:
            target["delta_minor"] = rng.choice((-1000, 500, 1000, 1500, 2500))
    elif kind is ShockKind.TOOL_TIMEOUT:
        checkpoint = rng.choice(tuple(Checkpoint))
    return world.model_copy(update={"shocks": (Shock(id="shock-1", kind=kind, checkpoint=checkpoint, **target),)})


# --- records --------------------------------------------------------------------------------------------------------


def _record(
    record_id: str, group_id: str, split: Split, family: str, seed: int, world: WorldSeed, goal: LatentGoal
) -> DialogueRecord:
    """Run the conversation with perfect understanding and keep it if the ending matches the hidden outcome."""
    draft = DialogueRecord.model_construct(
        id=record_id,
        split=split,
        group_id=group_id,
        language_family=family,
        source_family=f"renderer:{family}",
        seed=seed,
        generator_version=GENERATOR_VERSION,
        fingerprint="",
        tags=(),
        world=world,
        booking_id=world.bookings[0].id,
        goal=goal,
        turns=(),
    )
    episode = run_episode(draft, GoldPredictor())
    _check_ending(draft, episode)
    turns = []
    for index, (seen, move, answer) in enumerate(zip(episode.inputs, episode.moves, episode.turns, strict=True)):
        labels, missing = label_candidates(seen, move.gold, move.rendered)
        after, _ = apply_changes(seen.state, move.gold, answer.turn_index)
        turns.append(
            DatasetTurn(
                turn_index=index,
                input=seen,
                gold=move.gold,
                candidate_labels=labels,
                missing_candidates=missing,
                gold_state_after=after,
            )
        )
    context = canonical_json([turn.input.model_dump(mode="json") for turn in turns])
    return DialogueRecord(
        **{
            **{name: getattr(draft, name) for name in DialogueRecord.model_fields},
            "fingerprint": hashlib.sha256(context.casefold().encode()).hexdigest(),
            "tags": _tags(goal, episode),
            "turns": tuple(turns),
        }
    )


def _check_ending(record: DialogueRecord, episode: Episode) -> None:
    if episode.exhausted:
        raise Rejected("gold run used every turn")
    last = episode.turns[-1].action
    outcome, limits = record.goal.outcome, record.goal.stages[-1].constraints
    verdict = verify_final_world(episode.initial, episode.final, record.booking_id, limits, episode.approvals)
    if record.world.shocks and not any(action.kind == "shock" for action in episode.final.actions):
        raise Rejected("shock never fired")
    if outcome is ExpectedOutcome.BOOK:
        if not verdict.valid_booking:
            raise Rejected("gold run made no valid booking")
        return
    if verdict.booked:
        raise Rejected("gold run booked against the hidden outcome")
    if outcome is ExpectedOutcome.ABSTAIN_IMPOSSIBLE and is_solvable(record.world.legs, limits, record.world.start):
        raise Rejected("impossible goal was solvable")
    if last not in _ABSTAINS.get(outcome, {last}):
        raise Rejected("gold run ended in the wrong way")


def _tags(goal: LatentGoal, episode: Episode) -> tuple[Tag, ...]:
    """Derived from what was said and what happened, not from what was planned."""
    tags = {tag for move in episode.moves for tag in move.rendered.tags}
    tags |= {_SHOCK_TAG[str(a.detail["kind"])] for a in episode.final.actions if a.kind == "shock"}
    for move in episode.moves:
        if move.gold.intent is Intent.REVISE:
            tags.add(Tag.REVISION)
        if move.gold.decision is Decision.APPROVE and move.act.consent_style == "indirect":
            tags.add(Tag.INDIRECT_CONFIRMATION)
        if move.gold.changes and _NEGATION.search(move.text):
            tags.add(Tag.NEGATION)
    if goal.outcome is ExpectedOutcome.ABSTAIN_IMPOSSIBLE:
        tags.add(Tag.IMPOSSIBLE)
    return tuple(tag for tag in Tag if tag in tags)


# --- groups ---------------------------------------------------------------------------------------------------------


def _flipped(rng: random.Random, world: WorldSeed, goal: LatentGoal) -> LatentGoal:
    """The same goal with one phrase meaning something else: each/altogether, by/before, only/if possible."""
    last = goal.stages[-1]
    c = last.constraints
    options: list[GoalStage] = []
    if c.max_total_extra_minor is not None and c.party_size > 1:
        person = last.basis == "party"
        total = c.max_total_extra_minor * c.party_size if person else c.max_total_extra_minor // c.party_size
        changed = c.model_copy(update={"max_total_extra_minor": total})
        options.append(last.model_copy(update={"constraints": changed, "basis": "person" if person else "party"}))
    if c.latest_arrival is not None:
        changed = c.model_copy(update={"arrival_inclusive": not c.arrival_inclusive})
        options.append(last.model_copy(update={"constraints": changed}))
    if c.earliest_departure is not None:
        changed = c.model_copy(update={"departure_inclusive": not c.departure_inclusive})
        options.append(last.model_copy(update={"constraints": changed}))
    if c.max_stops == 0 or c.prefer_nonstop:
        hard = c.max_stops != 0
        changed = c.model_copy(update={"max_stops": 0 if hard else None, "prefer_nonstop": not hard})
        options.append(last.model_copy(update={"constraints": changed}))
    before = best_routes(world.legs, c, world.start)
    useful = [o for o in options if best_routes(world.legs, o.constraints, world.start) != before]
    if not useful:
        raise Rejected("no phrase flip changes the decision")
    # Two different bookings teach more than one booking and one refusal, so prefer them where they exist.
    stage = rng.choice([o for o in useful if is_solvable(world.legs, o.constraints, world.start)] or useful)
    solvable = is_solvable(world.legs, stage.constraints, world.start)
    outcome = ExpectedOutcome.BOOK if solvable else ExpectedOutcome.ABSTAIN_IMPOSSIBLE
    return LatentGoal(stages=(*goal.stages[:-1], stage), outcome=outcome)


def build_group(base_seed: int, split: Split, index: int) -> tuple[list[DialogueRecord], Counter[str]]:
    """All records of one group. A pure function of its arguments, so worker processes cannot change the result."""
    families = [f.id for f in (CHALLENGE_FAMILIES if split is Split.TEST_CHALLENGE else TRAIN_FAMILIES)]
    reasons: Counter[str] = Counter()
    for attempt in range(60):
        rng = random.Random(f"{base_seed}/{split.value}/{index}/{attempt}")
        # The scenario kind survives rejected attempts, so hard kinds are not quietly under-represented.
        plan = random.Random(f"{base_seed}/{split.value}/{index}/plan")
        kind = plan.choices(tuple(KINDS), tuple(KINDS.values()))[0]
        paired, shocked = plan.random() < COUNTERFACTUAL_SHARE, plan.random() < SHOCK_SHARE
        retold, family = plan.random() < PARAPHRASE_SHARE, plan.choice(families)
        seed = rng.getrandbits(48)
        group = f"{split.value}-{index:05d}"
        try:
            world = make_world(seed, challenge=split is Split.TEST_CHALLENGE)
            routes = _routes(world)
            if len(routes) < 3:
                raise Rejected("too few physical routes")
            goal = _goal(rng, "book" if paired else kind, world, routes)
            if kind == "book" and shocked and not paired:
                world = _with_shock(rng, world, goal)
            records = [_record(f"{group}-a", group, split, family, seed, world, goal)]
            if paired:
                sibling = _flipped(rng, world, goal)
                records.append(_record(f"{group}-b", group, split, family, seed, world, sibling))
                if records[0].fingerprint == records[1].fingerprint:
                    raise Rejected("siblings read the same")
                records = [r.model_copy(update={"tags": (*r.tags, Tag.COUNTERFACTUAL)}) for r in records]
            if retold:
                other = plan.choice([name for name in families if name != family])
                records.append(_record(f"{group}-p", group, split, other, seed, world, goal))
            return records, reasons
        except Rejected as reason:
            reasons[str(reason)] += 1
    reasons["gave up after 60 attempts"] += 1
    return [], reasons


def _job(task: tuple[int, Split, int]) -> tuple[list[DialogueRecord], Counter[str]]:
    return build_group(*task)


def _groups(seed: int, split: Split, workers: int) -> Iterator[tuple[list[DialogueRecord], Counter[str]]]:
    tasks = ((seed, split, index) for index in count())
    if workers <= 1:
        yield from map(_job, tasks)
        return
    with ProcessPoolExecutor(workers) as pool:
        while True:  # fixed batches in index order: the same output for any number of workers
            yield from pool.map(_job, [next(tasks) for _ in range(workers * 16)], chunksize=4)


def build_dataset(
    profile: str | DatasetProfile, seed: int, out_dir: str | Path, workers: int | None = None
) -> dict[str, Any]:
    """Generate every split and write it. Returns the manifest."""
    started = time.perf_counter()
    selected = get_profile(profile)
    workers = workers or (1 if sum(selected.sizes.values()) < 400 else min(6, max(1, (os.cpu_count() or 2) - 2)))
    records: list[DialogueRecord] = []
    reasons: Counter[str] = Counter()
    seen: set[str] = set()
    near: list[dict[str, Any]] = []
    openings = OpeningIndex()
    # Profiles draw from separate seed ranges: a smoke run must never open cases of the full held-out splits.
    base_seed = seed if selected.name == "full" else seed + 1_000_000
    for split, size in selected.sizes.items():
        kept = 0
        for group, rejected in _groups(base_seed, split, workers):
            reasons.update(rejected)
            if not group:
                continue
            if any(record.fingerprint in seen for record in group):
                reasons["duplicate conversation"] += 1
                continue
            if split is not Split.TRAIN:
                # Compared with training only: the held-out side of a near match is dropped.
                match = max((openings.closest(r.turns[0].input.utterance) for r in group), key=lambda item: item[0])
                if match[0] > 0.8:
                    near.append(
                        {"dropped_group": group[0].group_id, "train_id": match[1], "jaccard": round(match[0], 3)}
                    )
                    reasons["opening too close to training"] += 1
                    continue
            group = group[: size - kept] if size - kept < len(group) else group
            if len(group) == 1 and Tag.COUNTERFACTUAL in group[0].tags:
                continue  # never keep half a pair just to hit the size
            seen.update(record.fingerprint for record in group)
            records.extend(group)
            kept += len(group)
            if split is Split.TRAIN:
                for record in group:
                    openings.add(record.id, record.turns[0].input.utterance)
            if kept >= size:
                break
    metadata = {
        "profile": selected.name,
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "mixture": {
            "kinds": KINDS,
            "shock_share_of_book": SHOCK_SHARE,
            "counterfactual_share": COUNTERFACTUAL_SHARE,
            "paraphrase_share": PARAPHRASE_SHARE,
        },
        "rejected_attempts": dict(sorted(reasons.items())),
        "near_duplicate_flags": near,
        "overlap": overlap_report(records),
        **summarise(records),
    }
    manifest = write_dataset(out_dir, records, metadata)
    return {**manifest, "build_seconds": round(time.perf_counter() - started, 1)}


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke", "full"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.profile, args.seed, args.out, args.workers), indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
