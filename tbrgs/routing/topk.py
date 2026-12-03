"""The k cheapest routes, using the Assignment 2A search engine unchanged.

2A's `run_search` stops at the first goal. Here we reuse the same pieces
(`SearchSpace` for node creation and counting, `PriorityFrontier` for the
tie-breaking rules) but keep popping after a goal:

* The search is still a tree search. A child may not revisit a node on its own
  path, so every route returned is loop-free (no A-B-A-B).
* With a heuristic that never overestimates, goal nodes leave the frontier in
  order of cost, so the first k goals popped are the k cheapest routes.
  (Any cheaper unreturned route would have an ancestor on the frontier whose
  f-value is no larger than that route's cost, so it would be popped first.)
* A goal node is not expanded: a loop-free route ends the first time it
  reaches the destination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from route_finder.engine import SearchSpace
from route_finder.frontier import PriorityFrontier
from route_finder.problem import Problem

# Stops a runaway search (for example a bad heuristic on a dense graph) with a
# clear error instead of exhausting memory.
DEFAULT_MAX_NODES = 2_000_000


class SearchLimitError(RuntimeError):
    """Raised when the search creates more nodes than allowed."""


@dataclass(frozen=True)
class Route:
    """One route: the sites visited in order and its total cost."""

    path: List[int]
    cost: float


@dataclass(frozen=True)
class RouteSet:
    """The routes found (cheapest first) and how many tree nodes it took."""

    routes: List[Route]
    nodes_created: int


def top_k_routes(problem: Problem, k: int,
                 heuristic: Callable[[int], float],
                 max_nodes: int = DEFAULT_MAX_NODES) -> RouteSet:
    """Return up to `k` cheapest loop-free routes from the origin to the goal.

    `heuristic` must never overestimate the remaining cost, otherwise the
    routes may not come out in cost order. Fewer than `k` routes are returned
    if the graph does not contain that many.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    space = SearchSpace(problem)
    frontier = PriorityFrontier(lambda node: node.path_cost + heuristic(node.state))
    frontier.push(space.create_root())
    routes: List[Route] = []

    while len(frontier) > 0 and len(routes) < k:
        node = frontier.pop()
        if problem.is_goal(node.state):
            routes.append(Route(path=node.path(), cost=node.path_cost))
            continue
        if space.nodes_created > max_nodes:
            raise SearchLimitError(f"search created more than {max_nodes} nodes")
        frontier.extend(space.expand(node))

    return RouteSet(routes=routes, nodes_created=space.nodes_created)
