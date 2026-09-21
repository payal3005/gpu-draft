"""Generate isolated, replayable workload traces.

The arrival process uses a dedicated RNG so RL/MARL exploration cannot
change how many tasks arrive or which tasks arrive.
"""

from __future__ import annotations

import random

from workload.task_generator import EnhancedTask, TaskGenerator, TaskType


PATTERN_REQUESTS = {
    "light": (1, 3),
    "heavy": (8, 15),
    "burst": (0, 20),
    "peak": (12, 18),
    "off_peak": (0, 2),
    "mixed": (2, 12),
}


def _requests_for_step(pattern, rng):
    if pattern == "burst":
        if rng.random() < 0.7:
            return rng.randint(0, 2)
        return rng.randint(15, 20)
    low, high = PATTERN_REQUESTS[pattern]
    return rng.randint(low, high)


def _make_task(generator, rng):
    task_type = rng.choices(
        list(TaskType),
        weights=list(generator.task_weights.values()),
    )[0]
    profile = generator.workload_profiles[task_type]
    return EnhancedTask(
        task_type=task_type.value,
        memory_required=rng.randint(*profile["memory_range"]),
        execution_time=rng.randint(*profile["time_range"]),
        description=profile["description"],
        priority=profile["priority"],
    )


def generate_workload_trace(pattern, steps, seed):
    """Return a list of length `steps`; each entry is a list of tasks."""
    if pattern not in PATTERN_REQUESTS:
        raise ValueError(f"Unknown traffic pattern: {pattern}")
    rng = random.Random(seed)
    generator = TaskGenerator()
    trace = []
    for _ in range(steps):
        count = _requests_for_step(pattern, rng)
        trace.append([_make_task(generator, rng) for _ in range(count)])
    return trace


def trace_task_count(trace):
    return sum(len(step_tasks) for step_tasks in trace)
