from __future__ import annotations


class DependencyCycleError(ValueError):
    """A dependency graph contains a cycle."""


def dependency_order(graph: dict[str, list[str]]) -> list[str]:
    """Return dependencies before their dependents using depth-first traversal."""
    order: list[str] = []
    visited: set[str] = set()
    for root in graph:
        if root in visited:
            continue
        stack = [(root, iter(graph[root]))]
        active = {root: 0}
        while stack:
            node, dependencies = stack[-1]
            dependency = next(dependencies, None)
            if dependency is None:
                stack.pop()
                del active[node]
                visited.add(node)
                order.append(node)
                continue
            if dependency in active:
                cycle = [step for step, _ in stack[active[dependency] :]] + [dependency]
                raise DependencyCycleError(f"cyclic dependency: {' -> '.join(cycle)}")
            if dependency not in visited:
                active[dependency] = len(stack)
                stack.append((dependency, iter(graph[dependency])))
    return order
