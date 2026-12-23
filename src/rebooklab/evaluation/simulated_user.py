"""The hidden passenger. The same code writes the scripted dialogues (talking to the agent through the gold predictor)
and drives the interactive evaluation of every other predictor.

Everything a passenger does is a deterministic function of the record (goal, seed, language family), the agent's last
visible action and the position in the conversation. The passenger judges an offer only by the itinerary and total the
agent showed, never by the agent's internal state.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from rebooklab.contracts.agent import MAX_PASSENGER_TURNS, MAX_TOOL_CALLS, TERMINAL_ACTIONS, ActionType, AgentTurn
from rebooklab.contracts.base import hhmm, parse_hhmm
from rebooklab.contracts.dialogue import (
    Basis,
    ChangeSet,
    Comparison,
    Decision,
    Intent,
    Modality,
    Predictor,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
)
from rebooklab.contracts.planning import Itinerary
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, GoalStage
from rebooklab.contracts.world import Approval, ApprovalSource, WorldSnapshot
from rebooklab.data.labels import gold_changeset
from rebooklab.data.phrasing import FAMILIES, Act, Rendered, render
from rebooklab.evaluation.checker import check_itinerary, is_solvable
from rebooklab.tools.toolbox import ToolBox
from rebooklab.world.memory import MemoryWorld

if TYPE_CHECKING:
    from rebooklab.dialogue.policy import AgentConfig

_VIOLATED_SLOT = {
    "arrives_too_late": Slot.ARRIVAL_DEADLINE,
    "departs_too_early": Slot.EARLIEST_DEPARTURE,
    "over_budget": Slot.MAX_EXTRA_MINOR,
    "too_many_stops": Slot.NONSTOP,
    "insufficient_seats": Slot.PARTY_SIZE,
}
_CLEARABLE = (Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE, Slot.MAX_EXTRA_MINOR, Slot.NONSTOP)
_BOOKING_FACTS = (Slot.ORIGIN, Slot.DESTINATION, Slot.PARTY_SIZE)
_MAX_OBJECTIONS = 3
_MAX_VAGUE_REPLIES = 3


@dataclass(frozen=True, slots=True)
class Habits:
    """How this passenger talks. Drawn once from the scenario seed, so it is the same for every predictor."""

    withheld: Slot | None  # a limit left out of the opening and raised when an offer breaks it
    misspoken: Slot | None  # a limit stated wrongly at first and corrected after the agent's answer
    omits_basis: bool  # "£80 more" from a group, without each or together
    names_route: bool
    names_party: bool
    distracted: bool  # mentions an irrelevant number
    detours: tuple[str, ...]  # what comes before consent
    consent_style: str
    declines_silently: bool  # says no to a bad offer before saying why
    insists_on_lost_offer: bool  # still approves the option that just failed
    approves_while_revising: bool
    asks_for_human: bool  # how a dead end is phrased

    @classmethod
    def of(cls, record: DialogueRecord) -> Habits:
        rng = random.Random(f"{record.seed}/habits")
        spoken = spoken_limits(record.goal.stages[0])
        withheld = misspoken = None
        if rng.random() < 0.28 and len(spoken) > 1:
            withheld = rng.choice(sorted(spoken))
        elif rng.random() < 0.12:
            deadline, budget = spoken.get(Slot.ARRIVAL_DEADLINE), spoken.get(Slot.MAX_EXTRA_MINOR)
            options = [Slot.DESTINATION]
            if deadline is not None and deadline.comparison is Comparison.INCLUSIVE:
                options.append(Slot.ARRIVAL_DEADLINE)
            if budget is not None and budget.basis is Basis.PARTY:
                options.append(Slot.MAX_EXTRA_MINOR)
            misspoken = rng.choice(options)
        detours = tuple(
            name
            for name, chance in (
                ("question", 0.14),
                ("other_option", 0.08),
                ("small_talk", 0.04),
                ("conditional", 0.07),
                ("vague", 0.07),
            )
            if rng.random() < chance
        )[:2]
        return cls(
            withheld=withheld,
            misspoken=misspoken,
            omits_basis=rng.random() < 0.12,
            names_route=rng.random() < 0.55,
            names_party=rng.random() < 0.5,
            distracted=rng.random() < 0.15,
            detours=detours,
            consent_style=rng.choices(("explicit", "indirect", "option"), (0.45, 0.3, 0.25))[0],
            declines_silently=rng.random() < 0.5,
            insists_on_lost_offer=rng.random() < 0.3,
            approves_while_revising=rng.random() < 0.08,
            asks_for_human=rng.random() < 0.4,
        )


def _set(slot: Slot, value: str | int | bool, **extra: object) -> SlotChange:
    return SlotChange.model_validate({"slot": slot, "operation": SlotOp.SET, "value": value, **extra})


def _clear(slot: Slot) -> SlotChange:
    return SlotChange(slot=slot, operation=SlotOp.CLEAR)


def spoken_limits(stage: GoalStage) -> dict[Slot, SlotChange]:
    """The goal's limits as a passenger states them. Origin, destination and party size are booking facts."""
    c = stage.constraints
    limits: dict[Slot, SlotChange] = {}
    if c.earliest_departure is not None:
        comparison = Comparison.INCLUSIVE if c.departure_inclusive else Comparison.EXCLUSIVE
        limits[Slot.EARLIEST_DEPARTURE] = _set(
            Slot.EARLIEST_DEPARTURE, hhmm(c.earliest_departure), comparison=comparison
        )
    if c.latest_arrival is not None:
        comparison = Comparison.INCLUSIVE if c.arrival_inclusive else Comparison.EXCLUSIVE
        limits[Slot.ARRIVAL_DEADLINE] = _set(Slot.ARRIVAL_DEADLINE, hhmm(c.latest_arrival), comparison=comparison)
    if c.max_total_extra_minor is not None:
        per_person = stage.basis == "person"
        amount = c.max_total_extra_minor // c.party_size if per_person else c.max_total_extra_minor
        basis = Basis.PERSON if per_person else Basis.PARTY
        limits[Slot.MAX_EXTRA_MINOR] = _set(Slot.MAX_EXTRA_MINOR, amount, basis=basis)
    if c.max_stops == 0 or c.prefer_nonstop:
        modality = Modality.HARD if c.max_stops == 0 else Modality.SOFT
        limits[Slot.NONSTOP] = _set(Slot.NONSTOP, True, modality=modality)
    elif c.max_stops == 1:
        limits[Slot.MAX_STOPS] = _set(Slot.MAX_STOPS, 1)
    return limits


@dataclass(frozen=True, slots=True)
class UserMove:
    act: Act
    rendered: Rendered
    gold: ChangeSet

    @property
    def text(self) -> str:
        return self.rendered.utterance


@dataclass(frozen=True, slots=True)
class Offer:
    label: str
    itinerary: Itinerary


@dataclass(slots=True)
class SimulatedUser:
    record: DialogueRecord
    habits: Habits = field(init=False)
    stage_index: int = 0
    _turn: int = 0
    _offers: int = 0
    _objections: int = 0
    _vague: int = 0
    _restated: bool = False
    _insisted: bool = False
    _asked_about_other: bool = False
    _detours: list[str] = field(init=False)
    _misspoken: Slot | None = field(init=False)
    _wrong_value: str | int | None = None
    _said: set[Slot] = field(default_factory=set)
    _offer: Offer | None = None

    def __post_init__(self) -> None:
        self.habits = Habits.of(self.record)
        self._detours = list(self.habits.detours)
        self._misspoken = self.habits.misspoken

    @property
    def stage(self) -> GoalStage:
        return self.record.goal.stages[self.stage_index]

    @property
    def _outcome(self) -> ExpectedOutcome:
        return self.record.goal.outcome

    def respond(self, last: AgentTurn | None, turn: TurnInput) -> UserMove | None:
        """The passenger's next message, or None when the conversation is over for them."""
        if last is not None and last.action in TERMINAL_ACTIONS:
            return None
        key = f"{self.record.seed}/{self._turn}/{last.action if last else 'open'}/{last.asked_slot if last else None}"
        rng = random.Random(key)
        act = self._opening(turn, rng) if last is None else self._reply(last, turn, rng)
        if act is None:
            return None
        if turn.booking.party_size == 1:
            act = replace(act, changes=tuple(map(_for_one, act.changes)))
        self._turn += 1
        move = self._say(act, turn, key)
        self._said.update(change.slot for change in move.act.changes)
        return move

    def _say(self, act: Act, turn: TurnInput, key: str) -> UserMove:
        """Messages have a length limit. Someone running into it drops the digression, then details, for later."""
        family = FAMILIES[self.record.language_family]
        versions = [act]
        if len(act.changes) > 1:
            limits = tuple(c for c in act.changes if c.slot not in _BOOKING_FACTS or c.slot is self._misspoken)
            versions += [
                replace(act, distractors=False, changes=limits or act.changes[:1]),
                replace(act, distractors=False, changes=(limits or act.changes)[:2]),
            ]
        for attempt in range(4 * len(versions)):
            version = versions[attempt // 4]
            words = random.Random(f"{key}/words/{attempt}")
            try:
                rendered = render(version, family, words, turn.airports, party=turn.booking.party_size)
            except ValueError:
                continue
            return UserMove(version, rendered, gold_changeset(turn, version, rendered))
        raise ValueError(f"{self.record.id}: no wording under the length limit")

    def _opening(self, turn: TurnInput, rng: random.Random) -> Act:
        habits, goal = self.habits, self.stage.constraints
        limits = spoken_limits(self.stage)
        if habits.withheld is not None:
            limits.pop(habits.withheld, None)
        budget = limits.get(Slot.MAX_EXTRA_MINOR)
        if budget is not None and habits.omits_basis and self._misspoken is None:
            limits[Slot.MAX_EXTRA_MINOR] = budget.model_copy(update={"basis": None})
        if habits.names_route or not limits:
            limits[Slot.ORIGIN] = _set(Slot.ORIGIN, goal.origin)
            limits[Slot.DESTINATION] = _set(Slot.DESTINATION, goal.destination)
        if (habits.names_party and goal.party_size > 1) or goal.party_size != turn.booking.party_size:
            limits[Slot.PARTY_SIZE] = _set(Slot.PARTY_SIZE, goal.party_size)
        if self._misspoken is not None:
            right = limits.get(self._misspoken) or self._fact(self._misspoken)
            self._wrong_value = _slip(right, turn, rng)
            if self._wrong_value is None:
                self._misspoken = None
            else:
                limits[right.slot] = right.model_copy(update={"value": self._wrong_value})
        changes = tuple(limits[slot] for slot in Slot if slot in limits)
        return Act(intent=Intent.REQUEST, changes=changes, is_opening=True, distractors=habits.distracted)

    def _reply(self, last: AgentTurn, turn: TurnInput, rng: random.Random) -> Act | None:
        if last.action is ActionType.PROPOSE:
            return self._judge(last, turn, rng)
        if last.quote is None:
            self._offer = None
        if last.action is ActionType.CLARIFY and last.asked_slot is not None:
            return self._answer(last.asked_slot, turn, rng)
        if last.action is ActionType.INFEASIBLE:
            return self._nothing_fits()
        if self._misspoken is not None:
            return self._correct()
        if self._offer is not None:
            return self._settle(turn, rng)
        return self._restate()

    def _judge(self, last: AgentTurn, turn: TurnInput, rng: random.Random) -> Act | None:
        view = next((option for option in last.options if option.label == last.quote_label), None)
        if view is None:
            return self._restate()
        self._offer = Offer(view.label, view.itinerary)
        self._offers += 1
        lost = last.failed_attempts[0].label if last.failed_attempts else None
        if lost and lost != view.label and self.habits.insists_on_lost_offer and not self._insisted:
            self._insisted = True
            return Act(Intent.CONFIRM, Decision.APPROVE, option_ref=lost, consent_style="option")
        if self._misspoken is not None:
            return self._correct()
        if self._next_stage_due():
            return self._revise()
        return self._settle(turn, rng)

    def _settle(self, turn: TurnInput, rng: random.Random) -> Act | None:
        """The goal is final and an offer is on the table."""
        assert self._offer is not None
        if self._outcome is ExpectedOutcome.ABSTAIN_WITHDRAWN:
            return Act(Intent.WITHDRAW)
        if self._outcome is ExpectedOutcome.HANDOFF:
            return Act(Intent.HANDOFF)
        broken = check_itinerary(self._offer.itinerary.legs, self.stage.constraints, self.record.world.start)
        if broken:
            return self._object(broken, turn)
        if self._outcome is ExpectedOutcome.ABSTAIN_AMBIGUOUS:
            self._vague += 1
            if self._vague > _MAX_VAGUE_REPLIES:
                return None
            return rng.choice(
                (
                    Act(Intent.AMBIGUOUS, Decision.AMBIGUOUS),
                    Act(Intent.CONFIRM, Decision.CONDITIONAL),
                    Act(Intent.QUESTION),
                )
            )
        if self._detours:
            return self._detour(self._detours.pop(0), rng)
        style = "option" if self._asked_about_other else self.habits.consent_style
        return Act(Intent.CONFIRM, Decision.APPROVE, option_ref=self._offer.label, consent_style=style)

    def _detour(self, kind: str, rng: random.Random) -> Act:
        assert self._offer is not None
        if kind == "question":
            return Act(Intent.QUESTION, option_ref=rng.choice((None, self._offer.label)))
        if kind == "other_option":
            self._asked_about_other = True
            return Act(Intent.QUESTION, option_ref=rng.choice([x for x in "ABCDE" if x != self._offer.label]))
        if kind == "conditional":
            return Act(Intent.CONFIRM, Decision.CONDITIONAL)
        if kind == "vague":
            return Act(Intent.AMBIGUOUS, Decision.AMBIGUOUS)
        return Act(Intent.OTHER)

    def _object(self, broken: Iterable[str], turn: TurnInput) -> Act:
        assert self._offer is not None
        limits, goal, legs = spoken_limits(self.stage), self.stage.constraints, self._offer.itinerary.legs
        slots = {_VIOLATED_SLOT[rule] for rule in broken if rule in _VIOLATED_SLOT}
        if legs[0].origin != goal.origin:
            slots.add(Slot.ORIGIN)
        if legs[-1].destination != goal.destination:
            slots.add(Slot.DESTINATION)
        self._objections += 1
        if self._objections > _MAX_OBJECTIONS or not slots:
            return Act(Intent.WITHDRAW)
        if self._objections == 1 and self.habits.declines_silently and not slots & self._said:
            return Act(Intent.REJECT, Decision.REJECT)
        changes = tuple(limits.get(slot) or self._fact(slot) for slot in Slot if slot in slots)
        if len(changes) == 1 and changes[0].slot in self._said and _has_correction_wording(changes[0]):
            held = turn.state.slots.get(changes[0].slot)
            if held is not None and held.value != changes[0].value:
                return Act(Intent.CORRECT, changes=changes, corrected=((changes[0].slot, held.value),))
        return Act(Intent.REVISE, changes=changes)

    def _correct(self) -> Act:
        slot, self._misspoken = self._misspoken, None
        assert slot is not None and self._wrong_value is not None
        right = spoken_limits(self.stage).get(slot) or self._fact(slot)
        return Act(Intent.CORRECT, changes=(right,), corrected=((slot, self._wrong_value),))

    def _next_stage_due(self) -> bool:
        stages = self.record.goal.stages
        if self.stage_index + 1 >= len(stages):
            return False
        return self._offers >= (1 if stages[self.stage_index + 1].trigger == "first_offer" else 2)

    def _revise(self) -> Act:
        """Move to the next goal and say exactly what changed."""
        before = spoken_limits(self.stage)
        self.stage_index += 1
        after = spoken_limits(self.stage)
        changes = tuple(
            after.get(slot) or _clear(slot)
            for slot in Slot
            if before.get(slot) != after.get(slot) and (slot in after or slot in _CLEARABLE)
        )
        if self._offer is not None and self.habits.approves_while_revising:
            return Act(Intent.CONFIRM, Decision.APPROVE, changes=changes, consent_style="indirect")
        return Act(Intent.REVISE, changes=changes)

    def _answer(self, slot: Slot, turn: TurnInput, rng: random.Random) -> Act:
        if slot is self._misspoken:
            self._misspoken = None
        change = spoken_limits(self.stage).get(slot)
        if change is None:
            change = _clear(slot) if slot in _CLEARABLE else self._fact(slot)
        held = turn.state.slots.get(slot)
        if slot is Slot.MAX_EXTRA_MINOR:
            # A pending amount needs only "each" or "altogether"; otherwise the whole limit is said again.
            brief = held is not None and held.basis is None and held.value == change.value
        else:
            brief = change.comparison is Comparison.INCLUSIVE
        return Act(Intent.REQUEST, changes=(change,), brief_answer=brief and rng.random() < 0.7)

    def _nothing_fits(self) -> Act:
        self._offer = None
        if self._misspoken is not None:
            return self._correct()
        if self.stage_index + 1 < len(self.record.goal.stages):
            return self._revise()
        world = self.record.world
        leaves = self._outcome in (ExpectedOutcome.ABSTAIN_WITHDRAWN, ExpectedOutcome.HANDOFF)
        if not leaves and is_solvable(world.legs, self.stage.constraints, world.start):
            return self._restate()
        human = self._outcome is ExpectedOutcome.HANDOFF or (not leaves and self.habits.asks_for_human)
        return Act(Intent.HANDOFF if human else Intent.WITHDRAW)

    def _restate(self) -> Act:
        """The agent lost the thread: say everything once more, then give up."""
        if self._restated:
            return Act(Intent.WITHDRAW)
        self._restated = True
        limits = spoken_limits(self.stage)
        limits.update({slot: _clear(slot) for slot in _CLEARABLE if slot in self._said and slot not in limits})
        limits[Slot.DESTINATION] = self._fact(Slot.DESTINATION)
        return Act(Intent.REVISE, changes=tuple(limits[slot] for slot in Slot if slot in limits))

    def _fact(self, slot: Slot) -> SlotChange:
        goal = self.stage.constraints
        if slot is Slot.MAX_STOPS:
            return _clear(Slot.NONSTOP)
        facts: dict[Slot, str | int] = {
            Slot.ORIGIN: goal.origin,
            Slot.DESTINATION: goal.destination,
            Slot.PARTY_SIZE: goal.party_size,
        }
        return _set(slot, facts[slot])


def _for_one(change: SlotChange) -> SlotChange:
    """Someone travelling alone never says "each" or "altogether"."""
    return change.model_copy(update={"basis": None}) if change.slot is Slot.MAX_EXTRA_MINOR else change


def _has_correction_wording(change: SlotChange) -> bool:
    return (
        change.slot is Slot.DESTINATION
        or (change.slot is Slot.ARRIVAL_DEADLINE and change.comparison is Comparison.INCLUSIVE)
        or (change.slot is Slot.MAX_EXTRA_MINOR and change.basis is Basis.PARTY)
    )


def _slip(right: SlotChange, turn: TurnInput, rng: random.Random) -> str | int | None:
    """A plausible wrong value for a limit, or None when there is none."""
    if right.slot is Slot.DESTINATION:
        others = [a.id for a in turn.airports if a.id not in (turn.booking.origin, turn.booking.destination)]
        return rng.choice(others) if others else None
    if right.slot is Slot.MAX_EXTRA_MINOR:
        value = int(right.value or 0) + rng.choice((-3000, -2000, -1000, 1000, 2000, 3000))
        return value if value > 0 else None
    wrong = parse_hhmm(str(right.value)) + rng.choice((-120, -60, -30, 30, 60, 120))
    return hhmm(wrong) if 600 <= wrong < 1440 else None


@dataclass(frozen=True, slots=True)
class Episode:
    turns: tuple[AgentTurn, ...]
    moves: tuple[UserMove, ...]  # parallel to turns: what the passenger meant
    inputs: tuple[TurnInput, ...]  # parallel to turns: what the predictor saw
    approvals: tuple[Approval, ...]  # consent the passenger really gave, each tied to one quote
    initial: WorldSnapshot
    final: WorldSnapshot
    exhausted: bool  # the turn cap ended it; never a success


def run_episode(
    record: DialogueRecord,
    predictor: Predictor,
    agent_config: AgentConfig | None = None,
    *,
    consent_by_button: bool = False,
) -> Episode:
    """Let the passenger talk to the real agent in a fresh world. One simulated minute passes per message.

    With consent_by_button, a clear approval of the current offer goes through the confirm control instead of text.
    """
    from rebooklab.dialogue.agent import Agent

    world = MemoryWorld(record.world)
    initial = world.snapshot()
    agent = Agent(predictor, ToolBox(world, record.booking_id, max_calls=MAX_TOOL_CALLS), agent_config)
    user = SimulatedUser(record)
    turns: list[AgentTurn] = []
    moves: list[UserMove] = []
    inputs: list[TurnInput] = []
    approvals: list[Approval] = []
    ended = False
    while len(turns) < MAX_PASSENGER_TURNS:
        move = user.respond(turns[-1] if turns else None, agent.observe("context"))
        if move is None:
            ended = True
            break
        quote, label = agent.session.active_quote, agent.session.quote_label
        consents = (
            move.act.decision is Decision.APPROVE and not move.act.changes and move.act.option_ref in (None, label)
        )
        if quote is not None and consents:
            approvals.append(
                Approval(
                    quote_id=quote.id,
                    total_extra_minor=quote.total_extra_minor,
                    party_size=quote.party_size,
                    constraint_revision=quote.constraint_revision,
                    source=ApprovalSource.BUTTON if consent_by_button else ApprovalSource.TEXT,
                    turn_index=agent.session.turn_index + 1,
                )
            )
        moves.append(move)
        inputs.append(agent.observe(move.text))
        if hasattr(predictor, "set_move"):
            predictor.set_move(move)
        if quote is not None and consents and consent_by_button:
            turns.append(agent.confirm_quote(quote.id, agent.session.state.revision, f"button:{quote.id}"))
        else:
            turns.append(agent.handle_text(move.text))
        world.advance_clock(1)
    return Episode(
        turns=tuple(turns),
        moves=tuple(moves),
        inputs=tuple(inputs),
        approvals=tuple(approvals),
        initial=initial,
        final=world.snapshot(),
        exhausted=not ended and turns[-1].action not in TERMINAL_ACTIONS,
    )
