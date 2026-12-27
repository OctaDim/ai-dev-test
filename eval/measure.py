"""Local profiling. Never include text, object representations or paths in a result."""

from collections.abc import Callable
import statistics
import sys
import time
import tracemalloc

from pydantic import model_validator

from .metrics import Case, Strict


class Series(Strict):
    samples: list[int]
    median: float
    spread: int

    @classmethod
    def of(cls, samples: list[int]) -> "Series":
        return cls(
            samples=samples,
            median=statistics.median(samples),
            spread=max(samples) - min(samples),
        )


class Phase(Strict):
    elapsed_ns: Series
    cpu_ns: Series
    peak_python_bytes: Series


class Profile(Strict):
    index_bytes: int
    build: Phase
    requests: list[Phase | None]
    failed_requests: list[int]

    @model_validator(mode="after")
    def check_failures(self) -> "Profile":
        if self.failed_requests != [
            i for i, item in enumerate(self.requests, 1) if item is None
        ]:
            raise ValueError("inconsistent profiling failures")
        return self


def index_bytes(index: object) -> int:
    """Estimate the Python allocation size of the live in-memory index."""
    seen: set[int] = set()

    def size(value: object) -> int:
        if id(value) in seen:
            return 0
        seen.add(id(value))
        total = sys.getsizeof(value)
        if isinstance(value, dict):
            total += sum(size(k) + size(v) for k, v in value.items())
        elif isinstance(value, (list, tuple, set, frozenset)):
            total += sum(size(v) for v in value)
        if hasattr(value, "__dict__"):
            total += size(vars(value))
        return total

    return size(index)


def measure(operation: Callable[[], object], repeats: int = 5) -> Phase:
    # Timing and allocations use separate passes to avoid timing the profiler.
    elapsed, cpu, peaks = [], [], []
    for _ in range(repeats):
        started_cpu = time.process_time_ns()
        started = time.perf_counter_ns()
        result = operation()
        elapsed.append(time.perf_counter_ns() - started)
        cpu.append(time.process_time_ns() - started_cpu)
        del result
    for _ in range(repeats):
        tracemalloc.start()
        try:
            result = operation()
            peaks.append(tracemalloc.get_traced_memory()[1])
            del result
        finally:
            tracemalloc.stop()
    return Phase(
        cpu_ns=Series.of(cpu),
        elapsed_ns=Series.of(elapsed),
        peak_python_bytes=Series.of(peaks),
    )


def profile(build: Callable, cases: list[Case | None]) -> Profile:
    if tracemalloc.is_tracing():
        raise RuntimeError("profiler already active")
    system = build()
    size = index_bytes(system.r)
    # Include index materialization for both eager and request-local implementations.
    construction = measure(lambda: build().r)
    requests: list[Phase | None] = []
    for case in cases:
        if case is None:
            requests.append(None)
            continue
        question = case.question
        try:
            requests.append(measure(lambda: system.ask(question)))
        except Exception:
            # Preserve the scored result even when a timing pass fails.
            requests.append(None)
    return Profile(
        index_bytes=size,
        build=construction,
        requests=requests,
        failed_requests=[i for i, item in enumerate(requests, 1) if item is None],
    )
