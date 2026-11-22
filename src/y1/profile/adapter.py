"""Explicit API bindings to the original scorer; no LP/index implementations."""
import inspect
import math
from y1.profile.vendor import load


class Scorer:
    def __init__(self, root, bindings):
        self.module = load(root)
        self.bindings = bindings
        required = {"ccei", "garp", "mpi", "seu", "dutch_book"}
        if set(bindings) != required:
            raise ValueError("Declare API bindings for every required shared index")
        for name, binding in bindings.items():
            if set(binding) != {"symbol", "arguments", "result_key"}:
                raise ValueError(f"Incomplete scorer binding: {name}")
            if not callable(getattr(self.module, binding["symbol"], None)):
                raise ValueError(f"Original scorer does not export {binding['symbol']}")

    def __call__(self, name, payload):
        binding = self.bindings[name]
        function = getattr(self.module, binding["symbol"])
        arguments = {parameter: payload[field] for parameter, field in binding["arguments"].items()}
        inspect.signature(function).bind(**arguments)
        result = function(**arguments)
        if binding["result_key"] is not None:
            result = result[binding["result_key"]]
        if name == "garp":
            if result not in (True, False, 0, 1):
                raise ValueError("GARP binding must return whether exact GARP holds")
            return bool(result)
        result = float(result)
        if not math.isfinite(result):
            raise ValueError(f"Scorer returned nonfinite {name}")
        return result
