__version__ = "0.1.0"

__all__ = ["ReVisitAD", "__version__"]


def __getattr__(name):
    if name == "ReVisitAD":
        from .model import ReVisitAD

        return ReVisitAD
    raise AttributeError(name)
