from .base import BaseTaskAdapter, ClassificationResult, get_task, list_tasks, register_task

# Import task modules so they register themselves.
from . import bar  # noqa: F401
from . import celeba  # noqa: F401
from . import imagenet_bg  # noqa: F401
from . import imagenet100  # noqa: F401
from . import waterbird  # noqa: F401

__all__ = [
    "BaseTaskAdapter",
    "ClassificationResult",
    "get_task",
    "list_tasks",
    "register_task",
]
