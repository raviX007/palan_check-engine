"""Circuit breaker for external service calls.

States: CLOSED (normal) → OPEN (tripped, fast-fail) → HALF_OPEN (test probe) → CLOSED

Usage:
    result = await openai_breaker.call(my_async_fn, arg1, arg2)
    result = cohere_breaker.call_sync(my_sync_fn, arg1, arg2)
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(Exception):
    """Raised when a call is attempted against an open circuit."""


@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int = 5
    recovery_timeout: int = 60
    state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)

    async def call(self, func: Callable, *args: Any, **kwargs: Any) -> Any:
        self._maybe_transition_to_half_open()
        if self.state == CircuitState.OPEN:
            remaining = self.recovery_timeout - (time.time() - self._last_failure_time)
            raise CircuitOpenError(f"Circuit '{self.name}' OPEN — retry in {remaining:.0f}s")
        try:
            result = await func(*args, **kwargs) if asyncio.iscoroutinefunction(func) else func(*args, **kwargs)
            self._on_success()
            return result
        except CircuitOpenError:
            raise
        except Exception:
            self._on_failure()
            raise

    def call_sync(self, func: Callable, *args: Any, **kwargs: Any) -> Any:
        self._maybe_transition_to_half_open()
        if self.state == CircuitState.OPEN:
            remaining = self.recovery_timeout - (time.time() - self._last_failure_time)
            raise CircuitOpenError(f"Circuit '{self.name}' OPEN — retry in {remaining:.0f}s")
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except CircuitOpenError:
            raise
        except Exception:
            self._on_failure()
            raise

    def _maybe_transition_to_half_open(self) -> None:
        if self.state == CircuitState.OPEN:
            if time.time() - self._last_failure_time >= self.recovery_timeout:
                logger.info("[circuit:%s] OPEN → HALF_OPEN", self.name)
                self.state = CircuitState.HALF_OPEN

    def _on_success(self) -> None:
        if self.state != CircuitState.CLOSED:
            logger.info("[circuit:%s] → CLOSED (recovered)", self.name)
        self.state = CircuitState.CLOSED
        self._failure_count = 0

    def _on_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.time()
        if self._failure_count >= self.failure_threshold or self.state == CircuitState.HALF_OPEN:
            logger.warning("[circuit:%s] → OPEN (failures=%d)", self.name, self._failure_count)
            self.state = CircuitState.OPEN


# Module-level singletons — one per external service
openai_breaker = CircuitBreaker(name="openai", failure_threshold=5, recovery_timeout=60)
cohere_breaker = CircuitBreaker(name="cohere", failure_threshold=3, recovery_timeout=120)
qdrant_breaker = CircuitBreaker(name="qdrant", failure_threshold=10, recovery_timeout=30)
