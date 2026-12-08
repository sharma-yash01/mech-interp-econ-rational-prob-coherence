# Wiring: Binds declared profile metric names to study-owned scorers for Stage 0 economic
# evaluation. Called by econ_interp.stage0.runner.
"""Explicit bindings to study-owned metrics; preserve diagnostics via evaluate."""
import inspect
import math
from econ_interp.stage0.profile.vendor import load


class Scorer:
    def __init__(self, root=None, bindings=None):
        self.module=load(root)
        self.bindings=bindings or {}
        for name,binding in self.bindings.items():
            if set(binding)-{"symbol","arguments","result_key","options"} or not {"symbol","arguments","result_key"}<=set(binding):
                raise ValueError(f"Incomplete scorer binding: {name}")
            if not callable(getattr(self.module,binding["symbol"],None)):
                raise ValueError(f"Study-owned scorer does not export {binding['symbol']}")

    def evaluate(self,name,payload):
        function=getattr(self.module,name,None)
        fields=inspect.signature(function).parameters if callable(function) else {}
        binding=self.bindings.get(name,{"symbol":name,"arguments":{k:k for k in payload if k in fields},"result_key":None})
        function=getattr(self.module,binding["symbol"],None)
        if not callable(function): raise ValueError(f"Unavailable scorer capability: {name}")
        args={parameter:payload[field] for parameter,field in binding["arguments"].items()}
        options=binding.get("options",{})
        if set(args)&set(options): raise ValueError("Duplicate scorer arguments/options")
        args.update(options); inspect.signature(function).bind(**args)
        return function(**args)

    def __call__(self,name,payload):
        result=self.evaluate(name,payload)
        key=self.bindings.get(name,{}).get("result_key")
        if key is not None: result=result[key]
        elif isinstance(result,dict): result=result["feasible" if name in {"objective_eu","sarseu"} else "value"]
        if name in {"garp","objective_eu","sarseu"}: return bool(result)
        result=float(result)
        if not math.isfinite(result): raise ValueError(f"Nonfinite {name}")
        return result
