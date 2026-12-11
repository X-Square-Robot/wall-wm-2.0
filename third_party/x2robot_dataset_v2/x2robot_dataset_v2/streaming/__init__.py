"""Streaming dataloader (managed-buffer architecture).

New streaming path for JuiceFS-era storage: a global scheduler keeps a
managed buffer (the JuiceFS cache group) filled with episodes, leases
(episode, anchor) sampling work to nodes, and training only ever samples
data that is resident in the buffer.
"""
