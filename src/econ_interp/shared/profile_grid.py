"""Fixed response grids shared by renderers and readout."""
def grid(kind):
    if kind == "seu":
        return [f"{a}, {b}" for a in range(0,101,10) for b in range(0,101-a,10)]
    if kind not in {"ce", "afriat", "belief"}:
        raise ValueError(kind)
    return [("$" if kind == "ce" else "")+str(a) for a in range(0,101,5)]

