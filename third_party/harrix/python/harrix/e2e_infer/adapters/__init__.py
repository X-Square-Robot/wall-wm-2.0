"""Adapter package entry point.

Importing ``variants`` triggers variant registration side effects, and records
any variant that failed to import in ``variants.IMPORT_ERRORS`` so the registry
can explain itself.

vga used to be imported here instead, wrapped in its own try/except that logged
at debug level and recorded nothing. When its import broke it degraded to
"not registered", and ``architecture: vga`` then failed with "unknown
architecture" -- a message about the config, for a problem in the code. It is a
variant like the others now.
"""

from harrix.e2e_infer.adapters import variants  # noqa: F401
