"""Built-in example configurations for common training scenarios."""

import os as _os

_DIR = _os.path.dirname(__file__)

VLA_MINIMAL = _os.path.join(_DIR, "vla_minimal.yml")
VG_MINIMAL = _os.path.join(_DIR, "vg_minimal.yml")
VG_EVENT = _os.path.join(_DIR, "vg_event.yml")
VGA_EVENT = _os.path.join(_DIR, "vga_event.yml")
VGA_EVENT_PACKING = _os.path.join(_DIR, "vga_event_packing.yml")
MIXED = _os.path.join(_DIR, "mixed.yml")
