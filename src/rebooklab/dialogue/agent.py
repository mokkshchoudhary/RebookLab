"""Grounded dialogue loop over typed tools, planner, state fold, and guarded writes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from time import perf_counter

from rebooklab.contracts.agent import (
    TERMINAL_ACTIONS,
    ActionType,
    AgentTurn,
    FailedAttempt,
    GuardCode,
    Intervention,
    OptionView,
)
from rebooklab.contracts.base import parse_hhmm
from rebooklab.contracts.dialogue import (
    HISTORY_TURNS,
    AirportName,
    BookingFacts,
    ChangeSet,
    Decision,
    HistoryTurn,
    Intent,
    Prediction,
    Predictor,
    QuoteSummary,
    Slot,
    SlotDiff,
    Speaker,
    TurnInput,
    Unresolved,
    UnresolvedReason,
)
from rebooklab.contracts.planning import Constraints, Plan, RejectionCode
from rebooklab.contracts.world import (
    Approval,
    ApprovalSource,
    Booking,
    CommitRequest,
    ErrorCode,
    Operation,
    OperationStatus,
    QuoteRequest,
    Replacement,
    SearchRequest,
    ToolResult,
)
from rebooklab.dialogue import render
from rebooklab.dialogue.policy import AgentConfig, guard_prediction, least_certain_changed_slot
from rebooklab.dialogue.session import AgentSession
from rebooklab.dialogue.state import apply_changes, initial_state, to_constraints
from rebooklab.planning.planner import plan
from rebooklab.tools.toolbox import ToolBox, ToolBudgetExhausted


@dataclass
class TurnContext:
    """Values shared by every outcome produced while handling one passenger turn."""

    start: float
    utterance: str
    source: str = "text"
    prediction: Prediction | None = None
    interventions: list[Intervention] = field(default_factory=list)
    diff: tuple[SlotDiff, ...] = ()
    withdrawn_labels: tuple[str, ...] = ()
    failed_attempts: tuple[FailedAttempt, ...] = ()
    predictor_ms: float = 0.0


def _timed_out(result: ToolResult[Operation]) -> bool:
    return result.error is not None and result.error.code is ErrorCode.TIMEOUT


class Agent:
    def __init__(
        self,
        predictor: Predictor,
        toolbox: ToolBox,
        config: AgentConfig | None = None,
        session: AgentSession | None = None,
    ) -> None:
        self.predictor = predictor
        self.toolbox = toolbox
        self.config = config or AgentConfig()
        self.toolbox.max_calls = min(self.toolbox.max_calls, self.config.max_tool_calls)
        if session is None:
            self._booking = self._get_booking()
            state = initial_state(
                BookingFacts(
                    origin=self._booking.origin,
                    destination=self._booking.destination,
                    party_size=len(self._booking.passengers),
                )
            )
            self._session = AgentSession(booking=self._booking, state=state, tool_call_count=toolbox.call_count)
        else:
            self._session = session
            toolbox.restore_count(session.tool_call_count)
            self._booking = session.booking
        self._last_options: tuple[OptionView, ...] = ()
        self._event_start = 0

    @property
    def session(self) -> AgentSession:
        return self._session.model_copy(update={"tool_call_count": self.toolbox.call_count})

    def _get_booking(self) -> Booking:
        result = self.toolbox.get_booking(self.toolbox.booking_id)
        if result.error or result.data is None:
            raise ValueError("booking unavailable to this session")
        return result.data

    def observe(self, utterance: str) -> TurnInput:
        """Everything a predictor may see for this utterance."""
        quote, itinerary, label = (
            self._session.active_quote,
            self._session.quote_itinerary,
            self._session.quote_label,
        )
        summary = None
        if quote and itinerary and label:
            summary = QuoteSummary(
                label=label,
                total_extra_minor=quote.total_extra_minor,
                party_size=quote.party_size,
                departs=itinerary.departs,
                arrives=itinerary.arrives,
                stops=itinerary.stops,
            )
        return TurnInput(
            utterance=utterance,
            history=self._session.history[-HISTORY_TURNS:],
            last_question=self._session.last_question,
            booking=BookingFacts(
                origin=self._booking.origin,
                destination=self._booking.destination,
                party_size=len(self._booking.passengers),
            ),
            active_quote=summary,
            state=self._session.state,
            airports=tuple(AirportName(id=a.id, name=a.name) for a in self.toolbox.airports()),
        )

    def _next_label(self, route_id: str) -> str:
        mapping = dict(self._session.option_letters)
        if route_id not in mapping:
            used = set(mapping.values())
            # No option I: it reads as the pronoun. Past Z the route id itself is the label.
            mapping[route_id] = next((x for x in "ABCDEFGHJKLMNOPQRSTUVWXYZ" if x not in used), route_id)
            self._session = self._session.model_copy(update={"option_letters": mapping})
        return mapping[route_id]

    def _views(self, result: Plan) -> tuple[OptionView, ...]:
        all_itineraries = (*result.feasible, *(item.itinerary for item in result.rejected))
        for itinerary in sorted(all_itineraries, key=lambda item: item.route_id):
            self._next_label(itinerary.route_id)
        views = [
            OptionView(label=self._next_label(it.route_id), itinerary=it, feasible=True, rank=i)
            for i, it in enumerate(result.feasible, 1)
        ]
        views.extend(
            OptionView(
                label=self._next_label(item.itinerary.route_id),
                itinerary=item.itinerary,
                feasible=False,
                rejections=item.reasons,
            )
            for item in result.rejected
        )
        return tuple(sorted(views, key=lambda view: view.itinerary.route_id))

    def _facts(self, options: tuple[OptionView, ...]) -> set[str]:
        """What tools and the passenger said, for the check of every reply."""
        itineraries = [option.itinerary for option in options]
        if self._session.quote_itinerary:
            itineraries.append(self._session.quote_itinerary)
        facts = render.facts_for(itineraries)
        for slot, value in self._session.state.slots.items():
            facts.add(render.money(int(value.value)) if slot is Slot.MAX_EXTRA_MINOR else str(value.value))
        return facts

    def _finish(
        self,
        ctx: TurnContext,
        action: ActionType,
        reply: str,
        *,
        asked_slot: Slot | None = None,
        reason_codes: tuple[str, ...] = (),
        options: tuple[OptionView, ...] = (),
        binding: tuple[RejectionCode, ...] = (),
        replacement: Replacement | None = None,
        unused_budget_minor: int | None = None,
        facts: Iterable[str] = (),
    ) -> AgentTurn:
        try:
            render.verify_reply(reply, self._facts(options).union(facts))
        except ValueError:
            reply, reason_codes = render.UNVERIFIED, (*reason_codes, "reply_not_verified")
        self._session = self._session.model_copy(
            update={
                "turn_index": self._session.turn_index + 1,
                "tool_call_count": self.toolbox.call_count,
                "terminal": action if action in TERMINAL_ACTIONS else None,
                "last_question": asked_slot,
            }
        )
        if ctx.source == "text":
            history = (
                *self._session.history,
                HistoryTurn(speaker=Speaker.PASSENGER, text=ctx.utterance),
                HistoryTurn(speaker=Speaker.AGENT, text=reply),
            )
            self._session = self._session.model_copy(update={"history": history[-HISTORY_TURNS:]})
        return AgentTurn(
            turn_index=self._session.turn_index,
            utterance=ctx.utterance,
            source=ctx.source,
            prediction=ctx.prediction,
            interventions=tuple(ctx.interventions),
            state=self._session.state,
            diff=ctx.diff,
            action=action,
            asked_slot=asked_slot,
            reason_codes=reason_codes,
            options=options,
            binding=binding,
            quote=self._session.active_quote,
            quote_label=self._session.quote_label,
            withdrawn_labels=ctx.withdrawn_labels,
            failed_attempts=ctx.failed_attempts,
            replacement=replacement,
            unused_budget_minor=unused_budget_minor,
            tool_events=self.toolbox.events[self._event_start :],
            reply=reply,
            predictor_ms=ctx.predictor_ms,
            total_ms=(perf_counter() - ctx.start) * 1000,
        )

    def _ask(self, ctx: TurnContext, slot: Slot | None, reason: str, options: tuple[OptionView, ...] = ()) -> AgentTurn:
        counts = dict(self._session.clarification_counts)
        if slot is None:
            count = self._session.consent_clarifications + 1
            self._session = self._session.model_copy(update={"consent_clarifications": count})
        else:
            count = counts.get(slot, 0) + 1
            counts[slot] = count
            self._session = self._session.model_copy(update={"clarification_counts": counts})
        limit = 1 if reason == "party_mismatch" else self.config.max_repeat_question
        if count > limit:
            return self._finish(
                ctx,
                ActionType.HANDOFF,
                render.render_reply("handoff"),
                options=options,
                reason_codes=(reason, "repeat_limit"),
            )
        self._session = self._session.model_copy(
            update={
                "last_question": slot,
                "clarifications_total": self._session.clarifications_total + 1,
            }
        )
        quote = self._session.active_quote
        understood = None
        if reason == "low_confidence" and slot is not None:
            value = self._session.state.slots.get(slot)
            if value is not None:
                understood = render.understood_slot(slot, value)
        reply = render.render_reply(
            "clarify",
            slot=slot,
            label=self._session.quote_label if slot is None else None,
            party=quote.party_size if quote else len(self._booking.passengers),
            amount=quote.total_extra_minor if quote else None,
            reason=understood or "",
        )
        return self._finish(ctx, ActionType.CLARIFY, reply, asked_slot=slot, options=options, reason_codes=(reason,))

    def _search(self, constraints: Constraints) -> tuple[Plan | None, tuple[OptionView, ...], ErrorCode | None]:
        request = SearchRequest(origin=constraints.origin, destination=constraints.destination)
        result = self.toolbox.search_services(request)
        if result.error and result.error.code is ErrorCode.TIMEOUT:
            result = self.toolbox.search_services(request)
        if result.error or result.data is None:
            return None, (), result.error.code if result.error else ErrorCode.TIMEOUT
        legs = tuple(leg for leg in result.data.legs if leg.id != self._booking.original_leg_id)
        planned = plan(legs, constraints, self.toolbox.now())
        return planned, self._views(planned), None

    def _propose(self, ctx: TurnContext, planned: Plan, options: tuple[OptionView, ...]) -> AgentTurn:
        self._last_options = options
        best = planned.best
        if best is None:
            if planned.binding:
                reply = render.render_reply("infeasible", reason=render.rejection_summary(planned.binding))
                reason = tuple(code.value for code in planned.binding)
            else:
                reply = (
                    "Every feasible option you declined has been removed. "
                    "Which limit could move? No seats have been booked."
                )
                reason = ("all_options_rejected",)
            self._session = self._session.model_copy(
                update={"active_quote": None, "quote_label": None, "quote_itinerary": None}
            )
            return self._finish(
                ctx, ActionType.INFEASIBLE, reply, options=options, binding=planned.binding, reason_codes=reason
            )
        label = self._next_label(best.route_id)
        result = self.toolbox.issue_quote(
            QuoteRequest(
                booking_id=self.toolbox.booking_id,
                leg_ids=tuple(leg.id for leg in best.legs),
                constraint_revision=self._session.state.revision,
            )
        )
        if result.error and result.error.code is ErrorCode.TIMEOUT:
            result = self.toolbox.issue_quote(
                QuoteRequest(
                    booking_id=self.toolbox.booking_id,
                    leg_ids=tuple(leg.id for leg in best.legs),
                    constraint_revision=self._session.state.revision,
                )
            )
        if result.error or result.data is None:
            return self._finish(ctx, ActionType.UNRESOLVED, render.render_reply("unresolved"), options=options)
        self._session = self._session.model_copy(
            update={
                "active_quote": result.data,
                "quote_label": label,
                "quote_itinerary": best,
            }
        )
        reply = render.offer_text(label, best, {a.id: a.name for a in self.toolbox.airports()})
        alternatives = render.alternatives_text(options, label)
        if alternatives:
            reply += f" {alternatives}"
        change_text = render.change_summary(ctx.diff)
        if change_text:
            reply += f" {change_text}"
        if ctx.withdrawn_labels:
            reply += f" Option {ctx.withdrawn_labels[0]} was withdrawn after your request changed."
        if ctx.failed_attempts:
            attempt = ctx.failed_attempts[0]
            reply = f"{render.failed_attempt_text(attempt.label, attempt.error.value)} {reply}"
        if best.stops and self._session.state.slots.get(Slot.NONSTOP):
            reply += " A connection is needed because no nonstop option meets the limits."
        reply += f" Please confirm Option {label} at {render.money(best.total_extra_minor)}."
        return self._finish(ctx, ActionType.PROPOSE, reply, options=options)

    def _commit(self, ctx: TurnContext, quote_id: str, revision: int, key: str, source: ApprovalSource) -> AgentTurn:
        quote, itinerary, label = self._session.active_quote, self._session.quote_itinerary, self._session.quote_label
        if quote is None or itinerary is None or quote_id != quote.id or revision != self._session.state.revision:
            return self._ask(ctx, None, "approval_scope_mismatch")
        request = CommitRequest(
            idempotency_key=key,
            booking_id=self.toolbox.booking_id,
            quote_id=quote.id,
            constraint_revision=revision,
            approval=Approval(
                quote_id=quote.id,
                total_extra_minor=quote.total_extra_minor,
                party_size=quote.party_size,
                constraint_revision=revision,
                source=source,
                turn_index=self._session.turn_index + 1,
            ),
        )
        result = self.toolbox.commit_rebooking(request)
        if _timed_out(result):
            result = self._find_operation(key)
            if result.error and result.error.code is ErrorCode.NOT_FOUND:
                # The first request never arrived. Its key still protects against a second booking.
                result = self.toolbox.commit_rebooking(request)
                if _timed_out(result):
                    result = self._find_operation(key)
        operation = result.data
        if operation and operation.status is OperationStatus.COMMITTED and operation.replacement:
            budget = to_constraints(self._session.state).max_total_extra_minor
            unused = budget - quote.total_extra_minor if budget is not None else None
            deadline = self._session.state.slots.get(Slot.ARRIVAL_DEADLINE)
            spare = parse_hhmm(str(deadline.value)) - itinerary.arrives if deadline else None
            self._session = self._session.model_copy(
                update={
                    "active_quote": None,
                    "quote_label": None,
                    "quote_itinerary": None,
                    "last_operation_key": key,
                    "last_commit_request": request,
                    "last_replacement": operation.replacement,
                }
            )
            return self._finish(
                ctx,
                ActionType.BOOKED,
                render.booked_text(label or "", operation.replacement, quote, itinerary, spare, unused),
                replacement=operation.replacement,
                unused_budget_minor=unused,
                facts=render.facts_for((itinerary,), (quote.total_extra_minor, unused or 0)) | {f"{spare} minutes"},
            )
        if operation and operation.status is OperationStatus.FAILED and operation.error:
            return self._failed_commit(ctx, key, quote.id, label, operation.error.code)
        if result.error and result.error.code not in (ErrorCode.TIMEOUT, ErrorCode.NOT_FOUND):
            return self._failed_commit(ctx, key, quote.id, label, result.error.code)
        # Nobody can say whether the booking exists: never risk another economic action.
        return self._finish(
            ctx, ActionType.UNRESOLVED, render.render_reply("unresolved"), reason_codes=("commit_outcome_unknown",)
        )

    def _find_operation(self, key: str) -> ToolResult[Operation]:
        result = self.toolbox.get_operation(key)
        return self.toolbox.get_operation(key) if _timed_out(result) else result

    def _failed_commit(
        self, ctx: TurnContext, key: str, quote_id: str, label: str | None, error: ErrorCode
    ) -> AgentTurn:
        ctx.failed_attempts = (
            *ctx.failed_attempts,
            FailedAttempt(
                operation_key=key,
                label=label or "",
                quote_id=quote_id,
                error=error,
            ),
        )
        self._session = self._session.model_copy(
            update={
                "active_quote": None,
                "quote_label": None,
                "quote_itinerary": None,
            }
        )
        return self._replan_after_failure(ctx)

    def _replan_after_failure(self, ctx: TurnContext) -> AgentTurn:
        try:
            planned, options, error = self._search(to_constraints(self._session.state))
        except (ToolBudgetExhausted, ValueError):
            planned, options, error = None, (), ErrorCode.TIMEOUT
        if error or planned is None:
            return self._finish(ctx, ActionType.UNRESOLVED, render.render_reply("unresolved"))
        # Failed commits do not blacklist routes: availability and fare are freshly searched.
        return self._propose(ctx, planned, options)

    def _predict_and_guard(self, ctx: TurnContext) -> ChangeSet:
        turn = self.observe(ctx.utterance)
        t0 = perf_counter()
        ctx.prediction = self.predictor.predict(turn)
        ctx.predictor_ms = (perf_counter() - t0) * 1000
        changeset = ctx.prediction.changeset
        ctx.interventions.extend(
            guard_prediction(
                changeset,
                airport_ids=frozenset(item.id for item in turn.airports),
                option_labels=frozenset(self._session.option_letters.values()),
                active_label=self._session.quote_label,
                party_size=len(self._booking.passengers),
            )
        )
        if changeset.decision is Decision.APPROVE and not changeset.changes and self._session.active_quote is None:
            ctx.interventions = [i for i in ctx.interventions if i.code is not GuardCode.NO_ACTIVE_QUOTE]
        airports = frozenset(item.id for item in turn.airports)
        if any(i.code is GuardCode.INVALID_REFERENCE for i in ctx.interventions):
            changeset = changeset.model_copy(
                update={
                    "changes": tuple(
                        c
                        for c in changeset.changes
                        if not (c.slot in (Slot.ORIGIN, Slot.DESTINATION) and c.value not in airports)
                    ),
                    "option_ref": (
                        changeset.option_ref if changeset.option_ref in self._session.option_letters.values() else None
                    ),
                }
            )
        if any(i.code is GuardCode.PARTY_MISMATCH for i in ctx.interventions):
            changeset = changeset.model_copy(
                update={
                    "changes": tuple(c for c in changeset.changes if c.slot is not Slot.PARTY_SIZE),
                    "unresolved": (
                        *changeset.unresolved,
                        Unresolved(slot=Slot.PARTY_SIZE, reason=UnresolvedReason.PARTY_MISMATCH),
                    ),
                }
            )
        return changeset

    def _apply_prediction(self, ctx: TurnContext, changeset: ChangeSet) -> bool:
        previous = self._session.state
        state, ctx.diff = apply_changes(previous, changeset, self._session.turn_index + 1)
        changed = state.revision != previous.revision
        if changed:
            ctx.withdrawn_labels = (self._session.quote_label,) if self._session.quote_label else ()
            self._session = self._session.model_copy(
                update={
                    "active_quote": None,
                    "quote_label": None,
                    "quote_itinerary": None,
                    "rejected_routes": (),
                }
            )
        self._session = self._session.model_copy(update={"state": state})
        return changed

    def _handle_question(self, ctx: TurnContext, changeset: ChangeSet) -> AgentTurn:
        label = changeset.option_ref or self._session.quote_label
        option = next((item for item in self._last_options if item.label == label), None)
        if option is None and label == self._session.quote_label and self._session.quote_itinerary:
            option = OptionView(label=label or "", itinerary=self._session.quote_itinerary, feasible=True, rank=1)
        if option and option.feasible:
            reply = render.offer_text(option.label, option.itinerary, {a.id: a.name for a in self.toolbox.airports()})
        elif option:
            reasons = render.rejection_summary(reason.code for reason in option.rejections)
            reply = f"Option {option.label} is not feasible because it {reasons}. No seats have been booked."
        else:
            reply = "I can answer questions about the displayed options. No seats have been booked."
        return self._finish(ctx, ActionType.ANSWER, reply, options=(option,) if option else ())

    def _handle_approval(self, ctx: TurnContext, changeset: ChangeSet) -> AgentTurn | None:
        blocked = any(
            i.code
            in (
                GuardCode.INVALID_REFERENCE,
                GuardCode.CHANGE_WITH_APPROVAL,
                GuardCode.STALE_REFERENCE,
                GuardCode.NO_ACTIVE_QUOTE,
            )
            for i in ctx.interventions
        )
        if changeset.decision is Decision.APPROVE and not blocked and self._session.active_quote:
            return self._commit(
                ctx,
                self._session.active_quote.id,
                self._session.state.revision,
                f"{self.toolbox.booking_id}:{self._session.active_quote.id}",
                ApprovalSource.TEXT,
            )
        if changeset.decision is Decision.APPROVE and any(
            i.code is GuardCode.STALE_REFERENCE for i in ctx.interventions
        ):
            requested = next((v for v in self._last_options if v.label == changeset.option_ref and v.feasible), None)
            if requested:
                return self._quote_specific(ctx, requested)
            current, label = self._session.quote_itinerary, self._session.quote_label
            if current is not None and label is not None:
                reply = f"Option {changeset.option_ref} is unavailable. " + render.offer_text(
                    label, current, {a.id: a.name for a in self.toolbox.airports()}
                )
                return self._finish(ctx, ActionType.ANSWER, reply)
        return None

    def _handle_text_context(self, ctx: TurnContext) -> AgentTurn:
        changeset = self._predict_and_guard(ctx)
        if changeset.intent is Intent.WITHDRAW:
            state, ctx.diff = apply_changes(self._session.state, changeset, self._session.turn_index + 1)
            if self._session.quote_label:
                ctx.withdrawn_labels = (self._session.quote_label,)
            self._session = self._session.model_copy(
                update={
                    "state": state,
                    "active_quote": None,
                    "quote_label": None,
                    "quote_itinerary": None,
                }
            )
            return self._finish(ctx, ActionType.CLOSED, render.render_reply("closed"))
        if changeset.intent is Intent.HANDOFF:
            self._session = self._session.model_copy(
                update={"active_quote": None, "quote_label": None, "quote_itinerary": None}
            )
            return self._finish(ctx, ActionType.HANDOFF, render.render_reply("handoff"))
        self._apply_prediction(ctx, changeset)
        if any(i.code is GuardCode.PARTY_MISMATCH for i in ctx.interventions):
            return self._ask(ctx, Slot.PARTY_SIZE, "party_mismatch")
        if self._session.state.unresolved:
            return self._ask(ctx, self._session.state.unresolved[-1].slot, "unresolved_slot")
        if (
            any(i.code is GuardCode.CONDITIONAL_APPROVAL for i in ctx.interventions)
            or changeset.decision is Decision.AMBIGUOUS
        ):
            return self._ask(ctx, None, "consent_unclear")
        if changeset.decision is Decision.REJECT and not changeset.changes and self._session.last_question is not None:
            return self._ask(ctx, self._session.last_question, "low_confidence_rejected")
        if (
            changeset.decision is Decision.REJECT or changeset.intent is Intent.REJECT
        ) and self._session.quote_itinerary:
            rejected = (*self._session.rejected_routes, self._session.quote_itinerary.route_id)
            self._session = self._session.model_copy(
                update={"rejected_routes": rejected, "active_quote": None, "quote_label": None, "quote_itinerary": None}
            )
        low = (
            self.config.clarify_threshold is not None
            and ctx.prediction is not None
            and ctx.prediction.confidence < self.config.clarify_threshold
        )
        if low:
            slot = (
                least_certain_changed_slot(ctx.prediction, changeset.changes)
                if changeset.changes and ctx.prediction is not None
                else None
            )
            if slot is not None:
                ctx.interventions.append(Intervention(code=GuardCode.LOW_CONFIDENCE, slot=slot))
                return self._ask(ctx, slot, "low_confidence")
            if not changeset.changes:
                ctx.interventions.append(Intervention(code=GuardCode.LOW_CONFIDENCE))
                return self._ask(ctx, None, "low_confidence")
        # A changed question is a new request; only an unchanged question preserves the quote and state.
        if changeset.intent is Intent.QUESTION and not any(item.changed for item in ctx.diff):
            return self._handle_question(ctx, changeset)
        approved = self._handle_approval(ctx, changeset)
        if approved:
            return approved
        if changeset.intent in (Intent.OTHER, Intent.AMBIGUOUS) and not changeset.changes:
            return self._ask(ctx, None, "unclear_request")
        try:
            planned, options, error = self._search(to_constraints(self._session.state))
        except (ToolBudgetExhausted, ValueError):
            planned, options, error = None, (), ErrorCode.TIMEOUT
        if error or planned is None:
            return self._finish(
                ctx,
                ActionType.UNRESOLVED,
                render.render_reply("unresolved"),
                reason_codes=(error.value if error else "search_failed",),
            )
        if self._session.rejected_routes:
            planned = planned.model_copy(
                update={
                    "feasible": tuple(it for it in planned.feasible if it.route_id not in self._session.rejected_routes)
                }
            )
        return self._propose(ctx, planned, options)

    def handle_text(self, utterance: str) -> AgentTurn:
        ctx = TurnContext(start=perf_counter(), utterance=utterance)
        self._event_start = len(self.toolbox.events)
        if self._session.terminal:
            return self._finish(ctx, self._session.terminal, render.render_reply(self._session.terminal.value))
        if self._session.turn_index >= self.config.max_turns:
            return self._finish(ctx, ActionType.UNRESOLVED, render.render_reply("unresolved"))
        try:
            return self._handle_text_context(ctx)
        except ToolBudgetExhausted:
            return self._finish(
                ctx, ActionType.UNRESOLVED, render.render_reply("unresolved"), reason_codes=("tool_budget_exhausted",)
            )

    def _quote_specific(self, ctx: TurnContext, view: OptionView) -> AgentTurn:
        result = self.toolbox.issue_quote(
            QuoteRequest(
                booking_id=self.toolbox.booking_id,
                leg_ids=tuple(leg.id for leg in view.itinerary.legs),
                constraint_revision=self._session.state.revision,
            )
        )
        if result.error or result.data is None:
            return self._ask(ctx, None, "quote_refresh_failed")
        old = self._session.quote_label
        if old and old != view.label:
            ctx.withdrawn_labels = (old,)
        self._session = self._session.model_copy(
            update={"active_quote": result.data, "quote_label": view.label, "quote_itinerary": view.itinerary}
        )
        reply = render.offer_text(view.label, view.itinerary, {a.id: a.name for a in self.toolbox.airports()})
        reply += f" Please confirm Option {view.label} at {render.money(view.itinerary.total_extra_minor)}."
        return self._finish(ctx, ActionType.PROPOSE, reply)

    def confirm_quote(self, quote_id: str, session_revision: int, idempotency_key: str) -> AgentTurn:
        ctx = TurnContext(start=perf_counter(), utterance="", source="button")
        self._event_start = len(self.toolbox.events)
        if self._session.terminal:
            if (
                self._session.terminal is ActionType.BOOKED
                and idempotency_key == self._session.last_operation_key
                and self._session.last_commit_request is not None
                and self._session.last_commit_request.quote_id == quote_id
                and self._session.last_commit_request.constraint_revision == session_revision
                and self._session.last_replacement is not None
            ):
                replay = self.toolbox.commit_rebooking(self._session.last_commit_request)
                replacement = replay.data.replacement if replay.data else self._session.last_replacement
                return self._finish(ctx, ActionType.BOOKED, render.render_reply("booked"), replacement=replacement)
            return self._finish(ctx, self._session.terminal, render.render_reply(self._session.terminal.value))
        try:
            return self._commit(ctx, quote_id, session_revision, idempotency_key, ApprovalSource.BUTTON)
        except ToolBudgetExhausted:
            return self._finish(
                ctx, ActionType.UNRESOLVED, render.render_reply("unresolved"), reason_codes=("tool_budget_exhausted",)
            )
