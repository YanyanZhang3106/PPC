"""MoveBench: a benchmark for manipulating moving objects with chunked VLA policies."""
from .tasks import DYNAMIC_TASKS, TASK_GROUPS, TASKS, make_env, resolve_tasks

__all__ = ["TASKS", "DYNAMIC_TASKS", "TASK_GROUPS", "make_env", "resolve_tasks"]
