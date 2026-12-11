"""Weight identity used to invalidate VAP inference caches."""


def weight_signature(module):
    return tuple(
        (p.data_ptr(), p._version, p.dtype, p.device) for p in module.parameters()
    )
