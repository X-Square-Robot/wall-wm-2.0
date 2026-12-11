"""PI0 model implementation for wall-x."""

__all__ = ["PI0Pytorch", "PI0Config"]


def __getattr__(name: str):
    if name == "PI0Pytorch":
        from wall_x.model.pi0.pi0_pytorch import PI0Pytorch

        return PI0Pytorch
    if name == "PI0Config":
        from wall_x.model.pi0.pi0_config import PI0Config

        return PI0Config
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
