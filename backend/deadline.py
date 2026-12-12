"""Per-query deadline and cancellation shared by concurrent candidate workers."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from .reasoner_errors import QueryStopped

active_budget = ContextVar("query_budget", default=None)
thinking_enabled = ContextVar("query_thinking", default=False)


class Budget:
    def __init__(self, until, cancelled=None):
        self.until = until
        self.cancelled = cancelled

    def remaining(self):
        return max(0.0, self.until - perf_counter())

    def check(self):
        if (self.cancelled and self.cancelled.is_set()) or not self.remaining():
            raise QueryStopped("Query stopped before all candidates were inspected.")

    @contextmanager
    def use(self, thinking=False):
        budget = active_budget.set(self)
        mode = thinking_enabled.set(thinking)
        try:
            self.check()
            yield
        finally:
            thinking_enabled.reset(mode)
            active_budget.reset(budget)
