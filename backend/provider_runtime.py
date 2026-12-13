"""Keep provider settings and their client together for work already admitted."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock

from .reasoner import Reasoner


@dataclass
class Generation:
    settings: object
    reasoner: object
    users: int = 0
    retired: bool = False


class ProviderRuntime:
    def __init__(self, settings, reasoner):
        self.current = Generation(settings, reasoner)
        self.authorization_lock = reasoner.authorization_lock
        self.bound = ContextVar("workspace_provider", default=None)
        self.lock = Lock()

    @property
    def active(self):
        return self.bound.get() or self.current

    def replace(self, settings, store):
        with self.lock:
            old = self.current
            if old.settings == settings:
                return
            reasoner = Reasoner(settings, store)
            reasoner.authorization_lock = self.authorization_lock
            self.current = Generation(settings, reasoner)
            old.retired = True
            if not old.users:
                old.reasoner.close()

    def retain(self):
        with self.lock:
            provider = self.active
            provider.users += 1
            return provider

    def release(self, provider):
        with self.lock:
            provider.users -= 1
            if provider.retired and not provider.users:
                provider.reasoner.close()

    @contextmanager
    def bind(self, provider):
        token = self.bound.set(provider)
        try:
            yield
        finally:
            self.bound.reset(token)
            self.release(provider)

    def scope(self):
        return self.bind(self.retain())

    def job(self, callback, *args, **kwargs):
        provider = self.retain()

        def run():
            with self.bind(provider):
                return callback(*args, **kwargs)

        return run

    def close(self):
        with self.lock:
            self.current.retired = True
            if not self.current.users:
                self.current.reasoner.close()
