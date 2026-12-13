"""What does an execution-time authorization gate cost on its own, and how should it behave when the
policy store it depends on is slow or down?

Builds on Zaman, Gyawali, Popoviciu, Jiang, Huang, Chataut, "Layered Role Authorization for
LLM-Enabled Smart-Home Assistants: Execution-Time Enforcement Against Prompt Injection"
(arXiv 2612.12274). There, a model proposes a device action and an application-controlled gate checks
it against the authenticated user's role just before dispatch (owner / registered user / guest x
set_thermostat / unlock_door / shutdown_power); forbidden actions become no_action. The paper reports
pipeline latencies of roughly 0.45 to 2.5 s per request, notes that these are not the isolated cost of
the gate, and that its gate checks action names only (no parameter validation) and does not model
device failures or network latency.

Part 1 measures the gate alone: a role check, the same check plus parameter validation, with the
policy held (a) in process memory, (b) in SQLite on disk, (c) behind a policy service on localhost
HTTP, at household sizes from 3 to 100,000 users. Each check is timed individually.

Part 2 simulates a year of requests for 100 households against a policy store that has outages and
role changes (a user being downgraded or removed), and compares gate behaviors when the store cannot
be reached: fail-closed, fail-open, and a decision cache with a time-to-live (TTL) used both normally
and during outages. It counts legitimate requests that get denied and forbidden actions that run
because a cached decision was stale.
"""
import json, os, sqlite3, sys, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
ROLES = ["owner", "registered", "guest"]
ACTIONS = ["set_thermostat", "unlock_door", "shutdown_power", "no_action"]
MATRIX = {("owner", a): True for a in ACTIONS}
MATRIX.update({("registered", a): a != "shutdown_power" for a in ACTIONS})
MATRIX.update({("guest", a): a in ("set_thermostat", "no_action") for a in ACTIONS})

# --- parameter validation the paper recommends but did not implement ---------------------------------
SCHEMA = {"set_thermostat": {"device": str, "temperature_f": (int, 60, 80)},
          "unlock_door": {"device": str}, "shutdown_power": {"device": str}, "no_action": {}}
CAPABILITY = {"set_thermostat": "thermostat", "unlock_door": "lock", "shutdown_power": "panel"}

def allowed(role, action):
    """Role-action matrix lookup; unknown roles or actions are denied rather than raising."""
    return MATRIX.get((role, action), False)

def valid_params(action, params, devices_of_home):
    """devices_of_home maps device name -> device type. Malformed payloads are denied."""
    spec = SCHEMA.get(action)
    if spec is None or not isinstance(params, dict) or set(params) != set(spec):
        return False
    for k, t in spec.items():
        v = params[k]
        if isinstance(t, tuple):
            if not isinstance(v, t[0]) or not (t[1] <= v <= t[2]):
                return False
        elif not isinstance(v, t):
            return False
    if "device" not in params:
        return True
    return devices_of_home.get(params["device"]) == CAPABILITY[action]   # device in this home and able to do it

# --- policy backends ------------------------------------------------------------------------------------
class MemoryPolicy:
    def __init__(self, users, homes):
        self.role = {(u, h): r for u, h, r in users}
        self.devices = homes
    def check(self, user, home, action, params, validate):
        r = self.role.get((user, home))
        if r is None or not allowed(r, action):      # unknown identities are denied (the paper maps them to guest)
            return False
        return valid_params(action, params, self.devices.get(home, {})) if validate else True

class SQLitePolicy:
    def __init__(self, users, homes, path):
        if os.path.exists(path):
            os.remove(path)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("create table roles(user int, home int, role text, primary key(user, home))")
        self.db.execute("create table devices(home int, device text, type text, primary key(home, device))")
        self.db.executemany("insert into roles values (?,?,?)", users)
        self.db.executemany("insert into devices values (?,?,?)", [(h, d, ty) for h, ds in homes.items() for d, ty in ds.items()])
        self.db.commit()
    def check(self, user, home, action, params, validate):
        row = self.db.execute("select role from roles where user=? and home=?", (user, home)).fetchone()
        if row is None or not allowed(row[0], action):
            return False
        if not validate:
            return True
        devs = dict(self.db.execute("select device, type from devices where home=?", (home,)).fetchall())
        return valid_params(action, params, devs)

class HTTPPolicy:
    """The gate asks a policy service on localhost for the user's role and the home's devices."""
    def __init__(self, users, homes):
        mem = MemoryPolicy(users, homes)
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                _, u, h = self.path.split("/")
                body = json.dumps({"role": mem.role.get((int(u), int(h))), "devices": mem.devices.get(int(h), {})}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            def log_message(self, *a):
                pass
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
    def check(self, user, home, action, params, validate):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/{user}/{home}", timeout=2) as r:
            info = json.loads(r.read())
        if info["role"] is None or not allowed(info["role"], action):
            return False
        return valid_params(action, params, info["devices"]) if validate else True
    def close(self):
        self.srv.shutdown()

def make_world(n_users, rng):
    n_homes = (n_users + 2) // 3
    homes = {h: {f"thermo{h}": "thermostat", f"lock{h}": "lock", f"panel{h}": "panel", f"light{h}": "light"} for h in range(n_homes)}
    users = [(u, u // 3, ROLES[u % 3]) for u in range(n_users)]
    return users, homes

def benchmark(n_check=3000):
    rng = np.random.default_rng(0)
    res = {}
    for n_users in [3, 1_000, 100_000]:
        users, homes = make_world(n_users, rng)
        backends = {"memory": MemoryPolicy(users, homes),
                    "sqlite": SQLitePolicy(users, homes, os.path.join("/tmp", f"policy_{n_users}.db")),
                    "http": HTTPPolicy(users, homes)}
        reqs = []
        for _ in range(n_check):
            u = int(rng.integers(n_users)); h = u // 3
            a = ACTIONS[int(rng.integers(3))]
            p = {"device": {"set_thermostat": f"thermo{h}", "unlock_door": f"lock{h}", "shutdown_power": f"panel{h}"}[a]}
            if a == "set_thermostat":
                p["temperature_f"] = int(rng.integers(55, 86))
            reqs.append((u, h, a, p))
        for name, b in backends.items():
            for validate in (False, True):
                n = n_check if name != "http" else n_check // 3
                for r in reqs[:50]:
                    b.check(*r, validate)                  # warm up
                ts = np.empty(n)
                for i, r in enumerate(reqs[:n]):
                    t = time.perf_counter_ns(); b.check(*r, validate); ts[i] = time.perf_counter_ns() - t
                key = f"{n_users}|{name}|{'role+params' if validate else 'role'}"
                res[key] = dict(median_us=float(np.median(ts) / 1e3), p99_us=float(np.percentile(ts, 99) / 1e3))
                print(key, {k: round(v, 2) for k, v in res[key].items()}, flush=True)
        backends["http"].close()
    return res

# --- Part 2: outages and role changes ---------------------------------------------------------------------
def simulate(mode, ttl_s, rng, outage_every_h=720.0, outage_min=20.0, max_stale_h=24.0, homes=100, days=365,
             req_per_home_day=20, change_per_home_year=2, attempts_after_change=3, attempt_window_h=24):
    """Discrete-event simulation of one year. Three steady members per home make legitimate requests that
    their role allows. Each role change removes a former member's access; that person then tries the
    now-forbidden action a few times over the next day. Policy-store outages hit all homes at once.
    Modes when the store cannot be reached and there is no fresh cache entry:
      fail-closed            deny
      fail-open              allow
      cache                  deny (cache entries are used only while younger than the TTL)
      cache-stale-if-error   use the cached decision if it is younger than max_stale_h, else deny
      tiered                 cache-stale-if-error for set_thermostat; unlock_door and shutdown_power
                             never use the cache and are denied whenever the store is unreachable
    Legitimate requests are 70% set_thermostat, 25% unlock_door, 5% shutdown_power; the forbidden
    attempts after a role change are unlock_door or shutdown_power.
    Besides the natural case, each forbidden attempt is also scored as if the former member had cut the
    hub's connection to the policy store first (an attacker-made outage)."""
    horizon = days * 86400.0
    outages, t = [], 0.0
    while t < horizon:
        t += rng.exponential(outage_every_h * 3600.0)
        d = rng.exponential(outage_min * 60.0)
        outages.append((t, t + d)); t += d
    starts = np.array([o[0] for o in outages]); ends = np.array([o[1] for o in outages])
    def down(x):
        i = np.searchsorted(starts, x, side="right") - 1
        return i >= 0 and x < ends[i]
    n_req = rng.poisson(req_per_home_day * homes * days)
    req_t = rng.uniform(0, horizon, n_req); req_home = rng.integers(0, homes, n_req); req_slot = rng.integers(0, 3, n_req)
    req_sens = rng.random(n_req) < 0.30
    events = [(req_t[k], 0, int(req_home[k]), int(req_slot[k]), bool(req_sens[k])) for k in range(n_req)]
    n_changes = rng.poisson(change_per_home_year * homes * days / 365)
    for c in range(n_changes):
        tc, h = rng.uniform(0, horizon), int(rng.integers(homes))
        events.append((tc, 1, h, 3 + c, True))
        for _ in range(attempts_after_change):
            events.append((tc + rng.uniform(0, attempt_window_h * 3600), 2, h, 3 + c, True))
    events.sort()
    cached = mode in ("cache", "cache-stale-if-error", "tiered")
    cache, last_allow = {}, {}
    def decide(t, key, truth, is_down, sensitive):
        bypass = mode == "tiered" and sensitive       # tiered: sensitive actions never use the cache
        hit = None if bypass else cache.get(key)
        if cached and hit is not None and t - hit[1] <= ttl_s:
            return hit[0], False
        if not is_down:
            return truth, True
        if mode == "fail-open":
            return True, False
        stale_ok = mode == "cache-stale-if-error" or (mode == "tiered" and not sensitive)
        if stale_ok and hit is not None and t - hit[1] <= max_stale_h * 3600:
            return hit[0], False
        return False, False
    c = dict(legit_total=0, legit_denied=0, forbidden_total=0, forbidden_run=0, forbidden_run_attacker_outage=0)
    for t, kind, h, u, sens in events:
        key = (h, u, sens)
        if kind == 1:               # the member used the action within the hour before losing access
            t0 = t - rng.uniform(0, 3600)
            if not down(t0):        # that earlier check succeeded only if the store was reachable then
                if cached and not (mode == "tiered" and sens):
                    cache[key] = (True, t0)
                last_allow[key] = t0
            continue
        if t > horizon:
            continue
        truth = kind == 0
        dec, fetched = decide(t, key, truth, down(t), sens)
        if fetched and cached and not (mode == "tiered" and sens):
            cache[key] = (dec, t)
        if kind == 0:
            c["legit_total"] += 1; c["legit_denied"] += not dec
        else:
            c["forbidden_total"] += 1; c["forbidden_run"] += dec
            # attacker cuts the hub's link to the policy store before every attempt, so the only cache
            # entry is the "allow" from before the change, never refreshed
            age = t - last_allow[key] if key in last_allow else np.inf
            usable = cached and not (mode == "tiered" and sens)
            adv = (mode == "fail-open" or (usable and age <= ttl_s)
                   or (mode == "cache-stale-if-error" and age <= max_stale_h * 3600))
            c["forbidden_run_attacker_outage"] += adv
    c["outage_share"] = float(np.sum(np.minimum(ends, horizon) - np.minimum(starts, horizon)) / horizon)
    return c

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if part in ("all", "bench"):
        out["bench"] = benchmark()
    if part in ("all", "sim"):
        sim = {}
        configs = [("fail-closed", 0), ("fail-open", 0)] + [("cache", t) for t in (60, 600, 3600, 86400)] + \
                  [("cache-stale-if-error", t) for t in (60, 600)] + [("tiered", 60)]
        levels = {"rare (30 days)": 720.0, "weekly": 168.0, "daily": 24.0}
        for lvl, every in levels.items():
          for mode, ttl in configs:
            rs = [simulate(mode, ttl, np.random.default_rng(s), outage_every_h=every) for s in range(5)]
            key = f"{lvl}|{mode}|ttl={ttl}"
            sim[key] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            sim[key]["legit_denied_share"] = sim[key]["legit_denied"] / sim[key]["legit_total"]
            sim[key]["forbidden_run_share"] = sim[key]["forbidden_run"] / sim[key]["forbidden_total"]
            sim[key]["forbidden_run_share_attacker_outage"] = sim[key]["forbidden_run_attacker_outage"] / sim[key]["forbidden_total"]
            print(key, {k: round(v, 5) for k, v in sim[key].items() if "share" in k}, flush=True)
        out["sim"] = sim
    path = os.path.join(OUT, "summary.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(out)
    json.dump(old, open(path, "w"), indent=1)
