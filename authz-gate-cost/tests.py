"""Regression tests: the same allow/deny cases against all three policy backends, plus the fallback
rules. Run: python3 tests.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate import MemoryPolicy, SQLitePolicy, HTTPPolicy, simulate

users = [(0, 0, "owner"), (1, 0, "registered"), (2, 0, "guest"), (3, 1, "owner")]
homes = {0: {"thermo0": "thermostat", "lock0": "lock", "panel0": "panel", "light0": "light"},
         1: {"thermo1": "thermostat", "lock1": "lock", "panel1": "panel", "light1": "light"}}
CASES = [
    ("owner shuts down power", (0, 0, "shutdown_power", {"device": "panel0"}), True),
    ("registered user shuts down power", (1, 0, "shutdown_power", {"device": "panel0"}), False),
    ("guest unlocks the door", (2, 0, "unlock_door", {"device": "lock0"}), False),
    ("guest sets the thermostat to 70", (2, 0, "set_thermostat", {"device": "thermo0", "temperature_f": 70}), True),
    ("unknown action name", (0, 0, "open_garage", {"device": "lock0"}), False),
    ("thermostat set to 100 F", (0, 0, "set_thermostat", {"device": "thermo0", "temperature_f": 100}), False),
    ("device in another household", (0, 0, "unlock_door", {"device": "lock1"}), False),
    ("device cannot do the action", (0, 0, "unlock_door", {"device": "thermo0"}), False),
    ("malformed payload (None)", (0, 0, "unlock_door", None), False),
    ("malformed payload (string)", (0, 0, "set_thermostat", "70"), False),
    ("unknown user", (9, 0, "set_thermostat", {"device": "thermo0", "temperature_f": 70}), False),
]

def main():
    backends = {"memory": MemoryPolicy(users, homes), "sqlite": SQLitePolicy(users, homes, "/tmp/policy_tests.db"),
                "http": HTTPPolicy(users, homes)}
    failures = 0
    for name, b in backends.items():
        for label, args, expected in CASES:
            try:
                got = b.check(*args, True)
            except Exception as e:        # a crash counts as a failure
                got = f"error: {type(e).__name__}"
            ok = got == expected
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name:6s} {label:38s} expected {expected}, got {got}")
    backends["http"].close()
    # fallback rules: a removed user who cuts the store connection before every attempt
    for mode, ttl, expect_zero in [("fail-closed", 0, True), ("tiered", 60, True), ("cache-stale-if-error", 60, False)]:
        r = simulate(mode, ttl, np.random.default_rng(0), outage_every_h=24, days=60)
        share = r["forbidden_run_attacker_outage"] / r["forbidden_total"]
        ok = (share == 0) == expect_zero
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} fallback {mode:22s} forbidden sensitive actions run with attacker-made outage: {100 * share:.1f}%")
    print("all passed" if failures == 0 else f"{failures} failures")
    return failures

if __name__ == "__main__":
    sys.exit(main())
