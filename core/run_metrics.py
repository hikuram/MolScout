"""Per-process, exclusive wall time and uncached ASE calculator activity."""
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from weakref import WeakMethod


@dataclass
class Counts:
    wall_s: float = 0.
    calculator_s: float = 0.
    calculate_calls: int = 0
    force_evaluations: int = 0
    energy_only: int = 0
    failures: int = 0


class Metrics:
    def __init__(self):
        self.rows = {}
        self.name = None
        self.start = perf_counter()

    def switch(self, name):
        now = perf_counter()
        if self.name is not None:
            self.rows[self.name].wall_s += now - self.start
        self.name, self.start = name, now
        if name is not None:
            self.rows.setdefault(name, Counts())

    def save(self, output, phase, method, status):
        file = output / ("performance_refinement.csv" if phase == "deferred" else "performance.csv")
        if file.exists():  # The user can choose any filename for the result table.
            file = file.with_name("molscout_" + file.name)
        with file.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["phase", "method", "stage", "status", *asdict(Counts())])
            writer.writeheader()
            for name, counts in self.rows.items():
                writer.writerow(dict(phase=phase, method=method, stage=name, status=status, **asdict(counts)))


# Each worker runs one calculation at a time. Stages resume their parent timers
# on exit, including exceptions. The file contains no overlapping total row.
_active = None


@contextmanager
def measure(output, method, phase="primary"):
    global _active
    path = Path(output).resolve()
    previous = _active
    session = _active = Metrics()
    status = "interrupted"
    session.switch("other" if phase == "primary" else phase)
    try:
        yield session
        status = "finished"
    finally:
        session.switch(None)
        _active = previous
        try:
            session.save(path, phase, method, status)
        except OSError as exc:
            print(f"Could not save performance data: {exc}", flush=True)


@contextmanager
def stage(name):
    session = _active
    if session is None:
        yield
        return
    parent = session.name
    session.switch(name)
    try:
        yield
    finally:
        session.switch(parent)


def instrument(calc):
    """Intercept calculate, below get_property caching. Keep no strong GPU reference."""
    if _active is None or getattr(calc, "_molscout_measured", False):
        return calc
    original = WeakMethod(calc.calculate)

    def calculate(*args, **kwargs):
        method = original()
        if _active is None:
            return method(*args, **kwargs)
        row = _active.rows[_active.name]
        row.calculate_calls += 1
        before = getattr(method.__self__, "results", {}).get("forces")
        start = perf_counter()
        try:
            result = method(*args, **kwargs)
        except BaseException:
            row.failures += 1
            raise
        finally:
            row.calculator_s += perf_counter() - start
        results = method.__self__.results
        requested = kwargs.get("properties", args[1] if len(args) > 1 else ()) or ()
        forces = results.get("forces")
        if forces is not None and (forces is not before or "forces" in requested):
            row.force_evaluations += 1
        elif "energy" in results:
            row.energy_only += 1
        return result

    calc.calculate = calculate
    calc._molscout_measured = True
    return calc
