"""epilogue -- batch-level post-processing strategies.

This package splits the monolithic ``epilogue_processor.py`` into per-strategy
modules while preserving full backward compatibility.  Importing from
``x2robot_dataset_v2.processors.epilogue`` gives access to every public name
that was previously in ``epilogue_processor``.

All submodules are imported here so that ``@register_epilogue`` decorators
execute at import time and populate :data:`EPILOGUE_REGISTRY`.
"""

from x2robot_dataset_v2.processors.epilogue.base import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.vla_epilogue import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.vg_epilogue import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.vga_epilogue import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.vga_mot_epilogue import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.multimodal_epilogue import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.wallx_epilogue import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.wallx_packing_epilogue import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.epilogue.pi0_epilogue import *  # noqa: F401,F403
