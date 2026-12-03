"""Read policy-vector bounds from the executable that plays matches."""
import json
import subprocess

import numpy as np


class PolicyBounds:
    def __init__(self, binary):
        result = subprocess.run([binary, "policy_bounds"], capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        self.LO = np.asarray(data["lo"], dtype=float)
        self.HI = np.asarray(data["hi"], dtype=float)
        integer = np.asarray(data["integer"], dtype=float)
        self.N = data["n"]
        if (type(self.N) is not int or self.N < 1 or
            self.LO.shape != (self.N,) or self.HI.shape != (self.N,) or
            integer.shape != (self.N,) or not np.all(np.isfinite(self.LO)) or
            not np.all(np.isfinite(self.HI)) or np.any(self.HI <= self.LO) or
            not np.all(np.isfinite(integer)) or np.any((integer != 0) & (integer != 1))):
            raise ValueError("invalid policy bounds returned by simulator")
        self.data = data

    def to_unit(self, x):
        return (x - self.LO) / (self.HI - self.LO)

    def from_unit(self, x):
        return self.LO + np.clip(x, 0, 1) * (self.HI - self.LO)
