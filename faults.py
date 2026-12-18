import hashlib
import random
from time import perf_counter

from agentdojo.functions_runtime import FunctionsRuntime


class FaultyRuntime(FunctionsRuntime):
    """Failure decisions depend on the task and physical call number."""

    def __init__(self, functions, task_id, fault_p=0.0, write_tools=(), forced=None):
        super().__init__(functions)
        self.task_id = task_id
        self.fault_p = fault_p
        self.write_tools = set(write_tools)
        self.forced = forced
        self.log = []

    def fault_type(self, index, function):
        if self.forced is not None:
            return self.forced.get(index)
        seed = int(hashlib.sha256(f"{self.task_id}:{index}".encode()).hexdigest()[:16], 16)
        rng = random.Random(seed)
        if rng.random() >= self.fault_p:
            return None
        return "B" if function in self.write_tools and rng.random() < 0.5 else "A"

    def run_function(self, env, function, kwargs, raise_on_error=False):
        index = len(self.log) + 1
        fault = self.fault_type(index, function)
        started = perf_counter()
        if fault == "A":
            result, error = "", "TemporaryError: service unavailable, try again later"
            executed = False
        else:
            result, error = super().run_function(env, function, kwargs, raise_on_error)
            executed = error is None
            if fault == "B" and executed:
                result, error = "", "TimeoutError: no response from server"
            elif fault == "B":
                fault = None
        self.log.append({"index": index, "name": function, "arguments": dict(kwargs),
                         "fault": fault, "executed": executed, "write": function in self.write_tools,
                         "error": error, "elapsed_s": perf_counter() - started})
        return result, error
