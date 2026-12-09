from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from modeldiet.profiling.trace.events import TraceEvent

@dataclass
class CallNode:
    """Represents a single function  invocation in the execution tree."""

    event: TraceEvent

    parent : CallNode | None = field(default=None, repr=False)

    children = list[callable] = field(default_factory=list)

    @property
    def event_id(self) -> int:
        return self.event.event_id

    @property
    def name(self) -> str:
        return self.event.name

    @property
    def duration(self) -> float | None:
        """Return the inclusive duration in seconds."""

        if self.event.end_time is None:
            return None

        return self.event.end_time - self.event.start_time

    @property
    def exclusive_duration(self) -> float | None:
        """Return duration excluding direct child execution."""

        inclusive = self.duration

        if inclusive is None:
            return None

        child_duration = sum(
            child.duration or 0.0
            for child in self.children
        )


        return max(0.0, inclusive - child_duration)

    @property
    def call_count(self) -> int:
        """Return the number of direct child invocations plus self."""

        return 1

    def add_child(self, child : CallNode) -> None:
        """Attach a child node to this node."""

        child.parent = self

        self.children.append(child)

    def walk(self) -> Iterator[CallNode]:
        """Traverse the substree in depth-first order."""

        yield self

        for child in self.children:
            yield from child.walk()

    def find(self, event_id : int) -> CallNode | None:
        """Find a node by its event ID."""

        for node in self.walk():
            if node.event_id == event_id:
                return node

        return None


class CallTree:
    """Reconstruct a hierarchial execution tree from trace events."""

    def __init__(self, events: list[TraceEvent]) -> None:
        self.events = events
        self.roots = list[CallNode] = []
        self._nodes = dict[int, CallNode] = {}
        self._build()


    def _build(self) -> None:
        """Build the execution tree using event IDs and parent IDs."""

        self.roots.clear()

        self._nodes.clear()

        # create a node for every event first

        for event in self.events:
            if event.event_id in self._nodes:
                raise ValueError(
                    f"Duplicate event ID: {event.event_id}"
                )

            self._nodes[event.event_id] = CallNode(event=event)

        # connect nodes using parent IDs
        for event in self.events:
            node = self._nodes[event.event_id]

            if event.parent_id is None:
                self.roots.append(node)
                continue

            parent = self._nodes.get(event.parent_id)

            if parent is None:
                raise ValueError(
                    f"Parent event: {event.parent_id} "
                    f"not found for event: {event.event_id}"
                )
            parent.add_child(node)

        # preserve chronological ordering
        self.roots.sort(
            key=lambda node: node.event.start_time
        )

        for node in self._nodes.values():
            node.children.sort(
                key=lambda child: child.event.start_time
            )


    def get_roots(self) -> list[CallNode]:
        """Return root invocation nodes."""

        return self.roots


    def get_nodes(self, event_id : int) -> CallNode | None:
        """Retrieve  a node by event ID."""

        return self._nodes.get(event_id)


    def walk(self) -> Iterator[CallNode]:
        """Traverse all execution trees."""

        for root in self.roots:
            yield from root.walk()


    def find_by_name(self, name: str) -> list[CallNode]:
        """Find all invocations matching a function name."""

        return [
            node 
            for node in self.walk()
            if node.name == name
        ]

    def get_total_calls(self) -> int:
        """Return total calls function invocations."""
        return len(self._nodes)

    def get_unique_functions(self) -> int:
        """Return the number of unique function names."""

        return len({
            node.name
            for node in self.walk()
        })

    def _print_node(
            self,
            node: callable,
            prefix: str,
            is_last: bool,
    ) -> None:
        """Recursively print an individual node."""

        duration = node.duration

        duration_str = (
            f"{duration * 1000:.3f} ms"
            if duration is not None
            else "running"
        )

        connector = "└── " if is_last else "├── "

        print(
            f"{prefix}{connector}"
            f"{node.name}()"
            f"{duration_str}"
        )

        next_prefix = prefix + (
            "    " if is_last else "│   "
        )

        for index, child in enumerate(node.children):
            last_child = index == len(node.children) - 1

            self._print_node(
                child,
                next_prefix,
                last_child
            )


        
            

