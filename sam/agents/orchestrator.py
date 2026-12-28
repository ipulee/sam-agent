"""Durable Orchestrator coordinating ManagerAgent, WorkerAgents, HITL gate, and quota pauses."""

from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Callable

from sam.agents.manager import ExecutionPlan, ManagerAgent, PlannedSubtask
from sam.agents.workers import BaseWorker, WorkerContext, build_default_workers
from sam.config import Settings
from sam.core.rate_limiter import QuotaExhaustedError, RateLimitManager
from sam.core.state_manager import (
    StateManager,
    SubtaskRecord,
    SubtaskStatus,
    TaskRecord,
    TaskStatus,
)
from sam.memory.curator import MemoryCurator
from sam.agents.critic import CriticAgent
from sam.tools.search import SearchProvider

logger = logging.getLogger(__name__)

ApprovalCallback = Callable[[TaskRecord, ExecutionPlan], bool]
EventCallback = Callable[[str], None]
MemoryContextProvider = Callable[[str], object]


def _reconstruct_plan(task: TaskRecord, subtasks: list[SubtaskRecord]) -> ExecutionPlan:
    planned = [
        PlannedSubtask(
            seq=s.seq,
            title=s.title,
            worker_type=s.worker_type,
            instruction=s.instruction,
            depends_on=[int(d) for d in s.depends_on if isinstance(d, int)],
        )
        for s in subtasks
    ]
    return ExecutionPlan(
        summary=task.plan_summary or "",
        estimated_calls=len(planned) + 1,
        subtasks=planned,
    )


class Orchestrator:
    """Executes complex goals through durable, checkpointed Manager-Worker orchestration."""

    def __init__(
        self,
        *,
        settings: Settings,
        rate_limiter: RateLimitManager,
        state_manager: StateManager,
        manager: ManagerAgent | None = None,
        workers: dict[str, BaseWorker] | None = None,
        search_provider: SearchProvider | None = None,
        approval_callback: ApprovalCallback | None = None,
        on_event: EventCallback | None = None,
        memory_context_provider: MemoryContextProvider | None = None,
        memory_curator: MemoryCurator | None = None,
        critic: CriticAgent | None = None,
    ) -> None:
        self._settings = settings
        self._rate_limiter = rate_limiter
        self._state = state_manager
        self._manager = manager or ManagerAgent(rate_limiter)
        self._workers = workers or build_default_workers(
            rate_limiter,
            search_provider=search_provider,
        )
        self._approval_callback = approval_callback
        self._on_event = on_event
        self._memory_context_provider = memory_context_provider
        self._memory_curator = memory_curator
        self._critic = critic

    @contextlib.contextmanager
    def event_callback(self, callback: EventCallback | None):
        """Temporarily bind an event callback and always restore the previous one."""
        previous = self._on_event
        self._on_event = callback
        try:
            yield
        finally:
            self._on_event = previous

    def _emit(self, message: str) -> None:
        logger.info(message)
        if self._on_event is not None:
            self._on_event(message)

    async def _get_memory_context(self, goal: str) -> str:
        if self._memory_context_provider is None:
            return ""
        try:
            result = self._memory_context_provider(goal)
            if inspect.isawaitable(result):
                result = await result
            return str(result or "")
        except Exception as exc:
            logger.warning("memory_context_provider failed: %s", exc)
            return ""

    def recover_on_startup(self) -> dict[str, int]:
        """Recover subtasks left stuck in RUNNING after a crash/restart."""
        return self._state.recover_interrupted()

    async def run_goal(
        self,
        goal: str,
        *,
        auto_approve: bool = False,
    ) -> TaskRecord:
        """Create a new task for `goal` and drive it until completion or safe pause."""
        task = self._state.create_task(goal, status=TaskStatus.PENDING)
        self._emit(f"Created task {task.id}: {task.goal}")
        return await self.resume_task(task.id, auto_approve=auto_approve)

    async def resume_task(
        self,
        task_id: str,
        *,
        auto_approve: bool = False,
    ) -> TaskRecord:
        """Resume a persisted task from its current checkpointed status."""
        task = self._state.get_task(task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")

        if task.status in {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }:
            return task

        memory_context = await self._get_memory_context(task.goal)

        # Phase A: Planning.
        # A task paused by quota *during* planning has no subtasks yet, so it must
        # re-plan instead of falling through to the completion check and failing.
        has_subtasks = bool(self._state.list_subtasks(task.id))
        needs_planning = task.status in {TaskStatus.PENDING, TaskStatus.PLANNING} or (
            task.status == TaskStatus.WAITING_QUOTA and not has_subtasks
        )
        if needs_planning:
            self._state.update_task_status(task.id, TaskStatus.PLANNING)
            self._emit(f"[{task.id}] ManagerAgent is planning...")
            try:
                plan = await self._manager.create_plan(
                    goal=task.goal,
                    memory_context=memory_context,
                )
            except QuotaExhaustedError as exc:
                self._state.update_task_status(
                    task.id,
                    TaskStatus.WAITING_QUOTA,
                    error_message=str(exc),
                )
                self._state.log_event(task.id, "WAITING_QUOTA", str(exc), level="WARN")
                self._emit(f"[{task.id}] Paused for quota during planning: {exc}")
                return self._require_task(task.id)
            except Exception as exc:
                self._state.update_task_status(
                    task.id,
                    TaskStatus.FAILED,
                    error_message=str(exc),
                )
                self._state.log_event(task.id, "PLAN_FAILED", str(exc), level="ERROR")
                self._emit(f"[{task.id}] Planning failed: {exc}")
                return self._require_task(task.id)

            self._state.add_subtasks(task.id, [s.to_dict() for s in plan.subtasks])
            self._state.update_task_status(
                task.id,
                TaskStatus.AWAITING_APPROVAL
                if (not auto_approve and plan.estimated_calls > self._settings.approval_call_threshold)
                else TaskStatus.RUNNING,
                plan_summary=plan.summary,
                error_message="",
            )
            self._state.log_event(
                task.id,
                "PLAN_CREATED",
                f"Planned {len(plan.subtasks)} subtasks (~{plan.estimated_calls} calls)",
            )
            task = self._require_task(task.id)

        # Phase B: Human-in-the-Loop Approval Gate
        if task.status == TaskStatus.AWAITING_APPROVAL:
            subtasks = self._state.list_subtasks(task.id)
            plan = _reconstruct_plan(task, subtasks)
            if auto_approve:
                self._state.update_task_status(task.id, TaskStatus.RUNNING)
                self._state.log_event(task.id, "PLAN_APPROVED", "Auto-approved plan")
            elif self._approval_callback is not None:
                approved = bool(self._approval_callback(task, plan))
                if approved:
                    self._state.update_task_status(task.id, TaskStatus.RUNNING)
                    self._state.log_event(task.id, "PLAN_APPROVED", "Approved by user")
                else:
                    self._state.update_task_status(
                        task.id,
                        TaskStatus.CANCELLED,
                        error_message="Cancelled by user at approval gate.",
                    )
                    self._state.log_event(task.id, "PLAN_CANCELLED", "Rejected by user", level="WARN")
                    self._emit(f"[{task.id}] Cancelled by user.")
                    return self._require_task(task.id)
            else:
                self._emit(
                    f"[{task.id}] Awaiting approval (~{plan.estimated_calls} calls > "
                    f"threshold {self._settings.approval_call_threshold})."
                )
                return task
            task = self._require_task(task.id)

        # Phase C: Durable Worker Execution Loop
        if task.status in {TaskStatus.RUNNING, TaskStatus.WAITING_QUOTA}:
            self._state.update_task_status(task.id, TaskStatus.RUNNING, error_message="")

        while True:
            next_sub = self._state.get_next_runnable_subtask(task.id)
            if next_sub is None:
                break

            worker = self._workers.get(next_sub.worker_type) or self._workers["writer"]
            all_subs = self._state.list_subtasks(task.id)
            dep_outputs = self._gather_dependency_outputs(next_sub, all_subs)

            self._state.update_subtask_status(
                next_sub.id,
                SubtaskStatus.RUNNING,
                increment_attempts=True,
                error_message="",
            )
            self._emit(
                f"[{task.id}] Running step {next_sub.seq}: {next_sub.title} ({worker.worker_type})"
            )

            try:
                ctx = WorkerContext(
                    goal=task.goal,
                    subtask=next_sub,
                    dependency_outputs=dep_outputs,
                    memory_context=memory_context,
                )
                result_text = await worker.run(ctx)
                self._state.update_subtask_status(
                    next_sub.id,
                    SubtaskStatus.COMPLETED,
                    result_text=result_text,
                )
                self._state.log_event(
                    task.id,
                    "SUBTASK_COMPLETED",
                    f"Step {next_sub.seq} ({next_sub.title}) completed",
                    subtask_id=next_sub.id,
                )
            except QuotaExhaustedError as exc:
                self._state.update_subtask_status(
                    next_sub.id,
                    SubtaskStatus.WAITING_QUOTA,
                    error_message=str(exc),
                )
                self._state.update_task_status(
                    task.id,
                    TaskStatus.WAITING_QUOTA,
                    error_message=str(exc),
                )
                self._state.log_event(
                    task.id,
                    "WAITING_QUOTA",
                    f"Paused at step {next_sub.seq}: {exc}",
                    subtask_id=next_sub.id,
                    level="WARN",
                )
                self._emit(f"[{task.id}] Quota exhausted at step {next_sub.seq}. Saved for resume.")
                return self._require_task(task.id)
            except Exception as exc:
                self._state.update_subtask_status(
                    next_sub.id,
                    SubtaskStatus.FAILED,
                    error_message=str(exc),
                )
                self._state.update_task_status(
                    task.id,
                    TaskStatus.FAILED,
                    error_message=f"Subtask {next_sub.seq} failed: {exc}",
                )
                self._state.log_event(
                    task.id,
                    "SUBTASK_FAILED",
                    f"Step {next_sub.seq} failed: {exc}",
                    subtask_id=next_sub.id,
                    level="ERROR",
                )
                self._emit(f"[{task.id}] Step {next_sub.seq} failed: {exc}")
                return self._require_task(task.id)

        # Phase D: Completion Check & Synthesis
        final_subs = self._state.list_subtasks(task.id)
        if not final_subs or any(s.status != SubtaskStatus.COMPLETED for s in final_subs):
            msg = "Task stopped with incomplete or blocked subtasks."
            self._state.update_task_status(task.id, TaskStatus.FAILED, error_message=msg)
            self._state.log_event(task.id, "TASK_BLOCKED", msg, level="ERROR")
            return self._require_task(task.id)

        self._emit(f"[{task.id}] Synthesizing final answer...")
        try:
            final_output = await self._manager.synthesize(
                goal=task.goal,
                subtask_results=[
                    (s.seq, s.title, s.worker_type, s.result_text or "")
                    for s in final_subs
                ],
                memory_context=memory_context,
            )
        except QuotaExhaustedError as exc:
            self._state.update_task_status(
                task.id,
                TaskStatus.WAITING_QUOTA,
                error_message=str(exc),
            )
            self._state.log_event(
                task.id,
                "WAITING_QUOTA",
                f"Paused before synthesis: {exc}",
                level="WARN",
            )
            self._emit(f"[{task.id}] Quota exhausted before synthesis. Saved for resume.")
            return self._require_task(task.id)
        except Exception as exc:
            self._state.update_task_status(
                task.id,
                TaskStatus.FAILED,
                error_message=f"Synthesis failed: {exc}",
            )
            self._state.log_event(task.id, "SYNTHESIS_FAILED", str(exc), level="ERROR")
            return self._require_task(task.id)

        # Quality gate: verify factual grounding before completing and curating into ICM.
        if self._critic is not None:
            evidence = "\n\n".join(
                f"[Step {s.seq} — {s.title}]\n{(s.result_text or '').strip()}"
                for s in final_subs
            )
            try:
                critique = await self._critic.review(
                    goal=task.goal,
                    draft_output=final_output,
                    worker_evidence=evidence,
                )
                if not critique.approved and critique.revised_output:
                    final_output = critique.revised_output
                    self._state.log_event(
                        task.id,
                        "CRITIC_REVISED",
                        f"score={critique.score:.2f}; issues={critique.issues}",
                        level="WARN",
                    )
                    self._emit(
                        f"[{task.id}] Critic revised draft (score={critique.score:.2f}, "
                        f"{len(critique.issues)} issue(s) fixed)."
                    )
                else:
                    self._state.log_event(
                        task.id,
                        "CRITIC_APPROVED",
                        f"score={critique.score:.2f}; issues={len(critique.issues)}",
                    )
                    self._emit(
                        f"[{task.id}] Critic approved output (score={critique.score:.2f})."
                    )
            except Exception as exc:
                self._state.log_event(
                    task.id,
                    "CRITIC_SKIPPED",
                    f"Skipped critic review: {exc}",
                    level="WARN",
                )
                self._emit(f"[{task.id}] Critic skipped: {exc}")

        self._state.update_task_status(
            task.id,
            TaskStatus.COMPLETED,
            final_output=final_output,
            error_message="",
        )
        self._state.log_event(task.id, "TASK_COMPLETED", "Task completed successfully")
        self._emit(f"[{task.id}] Completed.")

        # Closed-loop ICM curation: never fail a completed task if curation hits a snag.
        if self._memory_curator is not None:
            try:
                stats = await self._memory_curator.curate_task(
                    task_id=task.id,
                    goal=task.goal,
                    final_output=final_output,
                    prior_memory=memory_context,
                )
                self._state.log_event(
                    task.id,
                    "MEMORY_CURATED",
                    f"ICM updated: {stats}",
                )
                self._emit(
                    f"[{task.id}] ICM memory updated "
                    f"(+{stats['entities_upserted']} entities, "
                    f"+{stats['relations_upserted']} relations, "
                    f"+{stats['knowledge_added']} notes)."
                )
            except Exception as exc:
                self._state.log_event(
                    task.id,
                    "MEMORY_CURATE_SKIPPED",
                    f"Skipped ICM curation: {exc}",
                    level="WARN",
                )
                self._emit(f"[{task.id}] ICM curation skipped: {exc}")

        return self._require_task(task.id)

    def _require_task(self, task_id: str) -> TaskRecord:
        task = self._state.get_task(task_id)
        assert task is not None
        return task

    @staticmethod
    def _gather_dependency_outputs(
        subtask: SubtaskRecord,
        all_subtasks: list[SubtaskRecord],
    ) -> list[tuple[int, str, str]]:
        outputs: list[tuple[int, str, str]] = []
        dep_set = set(subtask.depends_on)
        for candidate in all_subtasks:
            if candidate.status != SubtaskStatus.COMPLETED:
                continue
            if candidate.seq in dep_set or candidate.id in dep_set:
                outputs.append(
                    (candidate.seq, candidate.title, candidate.result_text or "")
                )
        return outputs
