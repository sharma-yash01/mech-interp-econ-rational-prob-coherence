"""Stage 0 public dispatcher, loaded only when invoked."""

def main(*args, **kwargs):
    from econ_interp.stage0.runner import main as dispatch
    return dispatch(*args, **kwargs)

__all__ = ["main"]
