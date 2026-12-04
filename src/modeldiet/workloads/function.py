"""Bind an ordinary Python callable and its arguments."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from modeldiet.workloads.base import BaseWorkload


class FunctionWorkload(BaseWorkload):
    """Bind a synchronous callable for execution.

    Parameters
    ----------
    function : callable
        Function or callable object to invoke.
    args : sequence, optional
        Positional arguments forwarded to the callable.
    kwargs : mapping, optional
        Keyword arguments forwarded to the callable.
    """

    def __init__(
        self,
        function: Callable[..., Any],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not callable(function):
            raise TypeError("function must be callable")
        self.function = function
        self.args = tuple(args)
        self.kwargs = dict(kwargs) if kwargs is not None else {}
        self.name = getattr(function, "__qualname__", type(function).__name__)

    def execute(self) -> Any:
        """Call the function and return its value."""
        return self.function(*self.args, **self.kwargs)
