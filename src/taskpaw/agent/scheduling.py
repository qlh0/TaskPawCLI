from collections.abc import Iterable, Mapping
from typing import Protocol, TypeVar

from taskpaw.plan.models import resources_conflict


class _ScheduledStep(Protocol):
    id: str

    def effective_resources(self) -> set[str]: ...


_Step = TypeVar("_Step", bound=_ScheduledStep)


def select_ready_steps(
    ready: Iterable[_Step], running: Mapping[str, set[str]], limit: int
) -> tuple[list[tuple[_Step, set[str]]], list[str]]:
    """Admit ready steps in order, with a zero limit meaning unlimited concurrency."""
    reserved: set[str] = set()
    for resources in running.values():
        reserved.update(resources)

    admitted: list[tuple[_Step, set[str]]] = []
    conflicts: list[str] = []
    for step in ready:
        if limit and len(running) + len(admitted) >= limit:
            break
        if step.id in running:
            continue
        resources = step.effective_resources()
        if resources_conflict(resources, reserved):
            conflicts.append(step.id)
            continue
        admitted.append((step, resources))
        reserved.update(resources)
    return admitted, conflicts
