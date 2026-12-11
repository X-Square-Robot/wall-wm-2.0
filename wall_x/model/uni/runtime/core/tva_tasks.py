# Extracted/adapted for standalone uni; see docs/THIRD_PARTY_NOTICES.md.
"""Text-video-action sample routes used inside one joint training batch."""


TVA_TASKS = ("ti2a", "ti2va", "ti2v", "tia2v", "tiv2a")
TVA_FIRST_RECIPE = {"ti2a": 5, "ti2va": 3, "tia2v": 2}
TVA_TI2VA_ONLY_RECIPE = {"ti2va": 1}
TVA_JOINT_VIDEO_LOSS_SCALE = 0.01


def validate_tva_task_mix(task_mix):
    if task_mix is None:
        return {}
    mix = dict(task_mix)
    if not mix:
        return {}
    unknown = sorted(set(mix) - set(TVA_TASKS))
    if unknown:
        raise ValueError(
            f"tva_task_mix contains unsupported task(s): {unknown}; "
            f"supported tasks are {TVA_TASKS}."
        )
    for task, weight in mix.items():
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise ValueError(
                f"tva_task_mix weights must be integer cycle counts, got {task}={weight!r}."
            )
        if weight <= 0:
            raise ValueError(
                f"tva_task_mix weights must be positive, got {task}={weight}."
            )
    return mix


def tva_task_cycle(task_mix):
    mix = validate_tva_task_mix(task_mix)
    if not mix:
        return ()
    return tuple(
        task
        for task in TVA_TASKS
        for _ in range(mix.get(task, 0))
    )


def build_tva_sample_tasks(task_mix, batch_size, sample_offset=0):
    cycle = tva_task_cycle(task_mix)
    if not cycle:
        raise ValueError("Cannot build TVA sample routes from an empty tva_task_mix.")
    size = int(batch_size)
    if size <= 0:
        raise ValueError(f"batch_size must be positive, got {size}.")
    offset = int(sample_offset)
    if offset < 0:
        raise ValueError(f"sample_offset must be non-negative, got {offset}.")
    return tuple(cycle[(offset + index) % len(cycle)] for index in range(size))


def normalize_tva_sample_tasks(task, batch_size):
    tasks = (task,) * int(batch_size) if isinstance(task, str) else tuple(task)
    if len(tasks) != int(batch_size):
        raise ValueError(
            "TVA task count must match batch size, got "
            f"{len(tasks)} tasks for batch size {int(batch_size)}."
        )
    unknown = sorted(set(tasks) - set(TVA_TASKS))
    if unknown:
        raise ValueError(
            f"TVA sample routes contain unsupported task(s): {unknown}; "
            f"supported tasks are {TVA_TASKS}."
        )
    return tasks


def resolve_validation_tva_task(task_mix):
    """Choose the action-generating validation flow for a TVA recipe."""
    mix = validate_tva_task_mix(task_mix)
    if not mix:
        return None
    for task in ("ti2va", "ti2a", "tiv2a", "tia2v", "ti2v"):
        if task in mix:
            return task
    raise AssertionError(f"validated TVA mix has no supported task: {mix}")


__all__ = [
    "TVA_FIRST_RECIPE",
    "TVA_JOINT_VIDEO_LOSS_SCALE",
    "TVA_TASKS",
    "TVA_TI2VA_ONLY_RECIPE",
    "build_tva_sample_tasks",
    "normalize_tva_sample_tasks",
    "resolve_validation_tva_task",
    "tva_task_cycle",
    "validate_tva_task_mix",
]
