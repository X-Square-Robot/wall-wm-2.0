"""The harrix-owned VGA implementation: one execution track, whole.

Everything the forward pass needs lives under here -- the model modules, the
denoising loops, the device-side primitives and the weight loading. Nothing
outside ``engines/`` imports any of it, which is what makes it a track rather
than part of the family.
"""
