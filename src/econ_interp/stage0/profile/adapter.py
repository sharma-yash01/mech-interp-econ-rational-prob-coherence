# Wiring: Binds declared profile metric names to study-owned scorers for Stage 0 economic
# evaluation. Called by econ_interp.stage0.runner.
"""Explicit bindings to study-owned metrics; preserve diagnostics via evaluate."""
import inspect
import math
from econ_interp.stage0.profile.vendor import load, verify


class Scorer:
    def __init__(self, root=None, bindings=None):
        self.module=load(root)
        self.bindings=bindings or {}
        self._implementation = verify(root)["sha256"]
        self._root = root
        for name,binding in self.bindings.items():
            if set(binding)-{"symbol","arguments","result_key","options"} or not {"symbol","arguments","result_key"}<=set(binding):
                raise ValueError(f"Incomplete scorer binding: {name}")
            if not callable(getattr(self.module,binding["symbol"],None)):
                raise ValueError(f"Study-owned scorer does not export {binding['symbol']}")

    @property
    def identity(self):
        from econ_interp.shared.io import digest
        return digest([self._implementation, self.bindings])

    def __reduce__(self):
        # The scorer module itself cannot be sent to worker processes; rebuild and reverify it there.
        return type(self), (self._root, self.bindings)

    def evaluate(self,name,payload):
        function=getattr(self.module,name,None)
        fields=inspect.signature(function).parameters if callable(function) else {}
        binding=self.bindings.get(name,{"symbol":name,"arguments":{k:k for k in payload if k in fields},"result_key":None})
        function=getattr(self.module,binding["symbol"],None)
        if not callable(function): raise ValueError(f"Unavailable scorer capability: {name}")
        args={parameter:payload[field] for parameter,field in binding["arguments"].items()}
        optional = set(inspect.signature(function).parameters) & {'choice_set', 'chosen_indices', 'budget_ids', 'state_probabilities'}
        args.update({key: payload[key] for key in optional if key not in args and key in payload})
        options=binding.get("options",{})
        if set(args)&set(options): raise ValueError("Duplicate scorer arguments/options")
        args.update(options)
        if name in {"menu_seu", "menu_objective_eu"}:
            from pathlib import Path
            from econ_interp.shared.config_data import parse_data
            args["scorer_identity"] = self._implementation
            if "deletions" in payload:
                args["deletions"] = payload["deletions"]
            path = Path(self._root)/"config/scientific-spec.yaml" if self._root else None
            if path and path.is_file():
                args["settings"] = parse_data(path.read_bytes())["profile"]["option_a_numerics"]
        inspect.signature(function).bind(**args)
        return function(**args)

    def __call__(self,name,payload):
        result=self.evaluate(name,payload)
        if isinstance(result, dict) and "verdict" in result:
            return result["verdict"]
        key=self.bindings.get(name,{}).get("result_key")
        if key is not None: result=result[key]
        elif isinstance(result,dict): result=result["feasible" if name in {"objective_eu","sarseu"} else "value"]
        if name in {"garp","objective_eu","sarseu"}: return bool(result)
        result=float(result)
        if not math.isfinite(result): raise ValueError(f"Nonfinite {name}")
        return result
