#!/usr/bin/env python3
"""Influence training run driver: selfplay -> shuffle -> train -> export -> rating, repeated.

Replaces run_influence.sh. One process (`runctl.py start`, run it in tmux) drives the loop;
the other commands talk to it through files in <run>/runctl/:

  start                         run the loop in the foreground, resuming where the last run stopped
  status [-n N]                 current stage, progress, pending requests and the last N generations
  pause [--after-stage|--after-gen]   default now: SIGSTOP the running stage (GPU memory stays allocated)
  resume                        continue after a pause (or retry a failed stage)
  stop [--now|--after-gen]      default: after the current stage. --now interrupts it (selfplay keeps
                                finished games, other stages are redone on the next start)
  cancel                        drop pending "after" pauses/stops
  log [-f] [STAGE]              tail the log of the current (or given) stage
  config                        check run.toml and print the settings
  rating [status|plot] [ARGS]   rate.py on this run's rating pool

run.toml is re-read before every stage, so edits apply from the next stage. selfplay.cfg is read
by katago at every selfplay start. Both are copied into each generation's folder.

Files: runctl/state.json (driver state), runctl/driver.log, runctl/stats.jsonl (one line per
generation), runctl/gens/NNNN/ (configs and stage logs of generation NNNN).
"""

import argparse
import contextlib
import copy
import ctypes
import datetime
import fcntl
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib

STAGES = ["selfplay", "shuffle", "train", "export", "rating"]

DEFAULT_CONFIG = {
    # Activated for the train scripts and rate.py, relative to the run dir. "" = this python.
    "venv": "../.venv",
    "katago": "engine/katago",
    "selfplay_config": "selfplay.cfg",
    "selfplay_args": [],
    "model": {
        "training_name": "b10c256nbt",
        "model_kind": "b10c256nbt-fson-mish-rvglr-bnh",
        "batch_size": 256,
        "lr_scale": 1.0,
        "train_args": [],
    },
    "generation": {
        "games": 6000,
        "samples_per_epoch": 1500000,
        "keep_target_rows": 1650000,
        "min_rows": 150000,
        "shuffle_threads": 16,
        "shuffle_tmp_dir": "train/ktmp",
        "shuffle_args": [],
        "export_prefix": "influence",
        "max_generations": 0,
    },
    "rating": {
        "batches": 4,
        "games": 32,
        "nets": 2,
        "visits": 16,
        "threads": 64,
        "state": "rating/rating_state.json",
        "rate_py": "",
        "args": [],
    },
}

POLL_SECONDS = 1.0
PROGRESS_SECONDS = 15.0
STOP_TIMEOUT_SECONDS = 900


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt_dur(seconds):
    if seconds is None:
        return "-"
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def die(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def write_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

def merge_config(defaults, user, where=""):
    out = copy.deepcopy(defaults)
    for key, val in user.items():
        name = where + key
        if key not in defaults:
            raise ValueError(f"unknown setting '{name}'")
        dval = defaults[key]
        if isinstance(dval, dict):
            if not isinstance(val, dict):
                raise ValueError(f"'{name}' must be a table")
            out[key] = merge_config(dval, val, name + ".")
        elif isinstance(dval, bool) or isinstance(val, bool):
            if not (isinstance(dval, bool) and isinstance(val, bool)):
                raise ValueError(f"'{name}' must be {type(dval).__name__}")
            out[key] = val
        elif isinstance(dval, float):
            if not isinstance(val, (int, float)):
                raise ValueError(f"'{name}' must be a number")
            out[key] = float(val)
        elif isinstance(dval, list):
            if not isinstance(val, list) or not all(isinstance(x, (str, int, float)) for x in val):
                raise ValueError(f"'{name}' must be a list of strings")
            out[key] = [str(x) for x in val]
        elif not isinstance(val, type(dval)):
            raise ValueError(f"'{name}' must be {type(dval).__name__}")
        else:
            out[key] = val
    return out


def load_config(run):
    path = os.path.join(run, "run.toml")
    with open(path, "rb") as f:
        cfg = merge_config(DEFAULT_CONFIG, tomllib.load(f))
    gen, rating = cfg["generation"], cfg["rating"]
    if gen["games"] <= 0:
        raise ValueError("generation.games must be > 0")
    if rating["batches"] < 0:
        raise ValueError("rating.batches must be >= 0")
    if rating["batches"] > 0 and (rating["games"] < 2 or rating["games"] % 2):
        raise ValueError("rating.games must be even and >= 2")
    if rating["nets"] < 2:
        raise ValueError("rating.nets must be >= 2")
    return cfg


# ----------------------------------------------------------------------------
# Paths and processes
# ----------------------------------------------------------------------------

class Run:
    def __init__(self, run_dir):
        self.dir = os.path.abspath(run_dir)
        self.ctl = os.path.join(self.dir, "runctl")
        self.state_path = os.path.join(self.ctl, "state.json")
        self.requests_dir = os.path.join(self.ctl, "requests")
        self.log_path = os.path.join(self.ctl, "driver.log")
        self.stats_path = os.path.join(self.ctl, "stats.jsonl")
        self.lock_path = os.path.join(self.ctl, "driver.lock")
        self.data = os.path.join(self.dir, "data")

    def path(self, p):
        return p if os.path.isabs(p) else os.path.join(self.dir, p)

    def gen_dir(self, gen):
        return os.path.join(self.ctl, "gens", f"{gen:04d}")

    def rate_py(self, cfg):
        if cfg["rating"]["rate_py"]:
            return self.path(cfg["rating"]["rate_py"])
        for p in [os.path.join(self.dir, "rating", "rate.py"),
                  os.path.join(os.path.dirname(os.path.abspath(__file__)), "rating", "rate.py")]:
            if os.path.exists(p):
                return p
        return None

    def python(self, cfg):
        if cfg["venv"]:
            p = os.path.join(self.path(cfg["venv"]), "bin", "python")
            if os.path.exists(p):
                return p
        return sys.executable

    def env(self, cfg):
        env = dict(os.environ)
        if cfg["venv"]:
            venv = os.path.abspath(self.path(cfg["venv"]))
            env["VIRTUAL_ENV"] = venv
            env["PATH"] = os.path.join(venv, "bin") + os.pathsep + env.get("PATH", "")
            env.pop("PYTHONHOME", None)
        env["KEEP_TARGET_ROWS"] = str(cfg["generation"]["keep_target_rows"])
        env["MIN_ROWS"] = str(cfg["generation"]["min_rows"])
        env["PYTHONUNBUFFERED"] = "1"
        return env


def process_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def process_tree(root):
    """root and all its descendants, parents first (from /proc)."""
    children = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d))
    out, todo = [], [root]
    while todo:
        pid = todo.pop(0)
        out.append(pid)
        todo.extend(children.get(pid, []))
    return out


def signal_tree(root, sig):
    # Twice, to catch processes started while the first pass ran
    for _ in range(2):
        for pid in process_tree(root):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, sig)


def _child_setup():
    # SIGTERM the stage if the driver dies; katago treats SIGTERM like SIGINT (keeps finished games)
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


# ----------------------------------------------------------------------------
# Selfplay games and stats
# ----------------------------------------------------------------------------

def list_sgfs(run):
    return set(glob.glob(os.path.join(run.data, "selfplay", "*", "sgfs", "*.sgfs")))


def count_lines(path, start=0):
    """Newlines in path from byte offset start. Returns (count, new offset)."""
    n = 0
    with open(path, "rb") as f:
        f.seek(start)
        while True:
            buf = f.read(1 << 22)
            if not buf:
                break
            n += buf.count(b"\n")
            start += len(buf)
    return n, start


MOVE_RE = re.compile(r";([BW])\[")
RESULT_RE = re.compile(r"RE\[([^\]]*)\]")


def game_stats(paths):
    games = moves = turns = 0
    results = {"W": 0, "B": 0, "draw": 0}
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, errors="replace") as f:
            for line in f:
                m = RESULT_RE.search(line)
                if not m:
                    continue
                games += 1
                res = m.group(1)
                results["W" if res.startswith("W+") else "B" if res.startswith("B+") else "draw"] += 1
                colors = MOVE_RE.findall(line)
                moves += len(colors)
                turns += sum(1 for a, b in zip(colors, colors[1:]) if a != b) + (1 if colors else 0)
    if not games:
        return {"games": 0}
    return {"games": games, "avg_turns": round(turns / games, 1), "avg_moves": round(moves / games, 1),
            "white_wins": results["W"], "black_wins": results["B"], "draws": results["draw"]}


def last_json_line(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            lines = [l for l in f.read().splitlines() if l.strip()]
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


def list_models(run):
    d = os.path.join(run.data, "models")
    return sorted(n for n in os.listdir(d) if os.path.exists(os.path.join(d, n, "model.bin.gz"))) \
        if os.path.isdir(d) else []


def newest_model(run):
    # Same choice as katago selfplay: the most recently written model file (sample counts restart on a new architecture)
    d = os.path.join(run.data, "models")
    models = list_models(run)
    return max(models, key=lambda n: os.path.getmtime(os.path.join(d, n, "model.bin.gz"))) if models else None


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def new_state():
    return {
        "gen": 1, "stage": "selfplay", "status": "idle", "driver_pid": None, "child_pid": None,
        "stage_started": None, "paused_since": None, "paused_seconds": 0.0,
        "pending_pause": None, "pending_stop": None, "message": "",
        "gen_started": None, "stage_seconds": {}, "selfplay_files": {}, "games_done": 0,
        "models_before_export": None, "exported": None, "gens_this_start": 0,
    }


class StopNow(Exception):
    pass


class Driver:
    def __init__(self, run):
        self.run = run
        self.state = read_json(run.state_path) or new_state()
        for k, v in new_state().items():
            self.state.setdefault(k, v)
        self.cfg = None
        self.proc = None
        self.interrupts = 0
        self.stop_now = False

    # --- bookkeeping ---
    def log(self, msg):
        line = f"[{now_str()}] {msg}"
        with contextlib.suppress(OSError):  # the terminal may be gone (closed tmux pane)
            print(line, flush=True)
        with open(self.run.log_path, "a") as f:
            f.write(line + "\n")

    def save(self):
        write_json_atomic(self.run.state_path, self.state)

    def reload_config(self):
        try:
            cfg = load_config(self.run.dir)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
            if self.cfg is None:
                die(f"run.toml: {e}")
            self.log(f"WARNING: run.toml not reloaded, keeping the previous settings: {e}")
            return
        if self.cfg is not None and cfg != self.cfg:
            self.log("run.toml changed, using the new settings")
        self.cfg = cfg

    def on_signal(self, signum, _frame):
        self.interrupts += 1
        if self.interrupts == 1:
            self.stop_now = True
        elif self.proc is not None:
            signal_tree(self.proc.pid, signal.SIGKILL)

    # --- requests from runctl commands ---
    def handle_requests(self):
        files = sorted(glob.glob(os.path.join(self.run.requests_dir, "*.json")))
        for path in files:
            req = read_json(path, {})
            os.remove(path)
            cmd, when = req.get("cmd"), req.get("when")
            st = self.state
            if cmd == "pause" and when == "now":
                if self.proc is not None and st["paused_since"] is None:
                    signal_tree(self.proc.pid, signal.SIGSTOP)
                    st["paused_since"] = time.time()
                    st["status"] = "paused"
                    self.log(f"paused {st['stage']} (pid {self.proc.pid})")
                elif self.proc is None:
                    st["pending_pause"] = "stage"
            elif cmd == "pause":
                st["pending_pause"] = when
                self.log(f"will pause after the current {when}")
            elif cmd == "resume":
                st["pending_pause"] = None
                if self.proc is not None and st["paused_since"] is not None:
                    signal_tree(self.proc.pid, signal.SIGCONT)
                    st["paused_seconds"] += time.time() - st["paused_since"]
                    st["paused_since"] = None
                    st["status"] = "running"
                    self.log(f"resumed {st['stage']}")
                elif self.proc is None:
                    st["resume"] = True
            elif cmd == "stop" and when == "now":
                self.stop_now = True
            elif cmd == "stop":
                st["pending_stop"] = when
                self.log(f"will stop after the current {when}")
            elif cmd == "cancel":
                st["pending_pause"] = st["pending_stop"] = None
                self.log("pending pause/stop cancelled")
        if files:
            self.save()

    def idle_wait(self, status, message):
        """Wait while no stage runs (paused between stages, or a failed stage). Returns on resume."""
        st = self.state
        st["status"], st["message"], st["resume"] = status, message, False
        self.save()
        self.log(f"{message}; `runctl.py resume` to continue")
        while not st["resume"]:
            if self.stop_now:
                raise StopNow()
            time.sleep(POLL_SECONDS)
            self.handle_requests()
            if st["pending_stop"]:
                raise StopNow()
        st["resume"], st["message"], st["pending_pause"] = False, "", None
        st["status"] = "running"
        self.save()

    # --- running a stage process ---
    def run_proc(self, cmd, cwd, log_path, on_poll=None):
        """Run one stage process. Returns its return code, or None if stopped by `stop --now`."""
        st = self.state
        with open(log_path, "a") as logf:
            logf.write(f"\n===== {now_str()} {' '.join(cmd)}\n")
            logf.flush()
            self.proc = subprocess.Popen(cmd, cwd=cwd, env=self.run.env(self.cfg), stdout=logf,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True, preexec_fn=_child_setup)
        st["child_pid"], st["status"] = self.proc.pid, "running"
        self.save()
        last_poll = 0.0
        stopping_since = None
        try:
            while self.proc.poll() is None:
                time.sleep(POLL_SECONDS)
                self.handle_requests()
                if self.stop_now and stopping_since is None:
                    stopping_since = time.time()
                    self.log(f"stopping {st['stage']} now (SIGINT to pid {self.proc.pid}, Ctrl-C again to kill)")
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(self.proc.pid, signal.SIGINT)
                    if st["paused_since"] is not None:
                        signal_tree(self.proc.pid, signal.SIGCONT)
                        st["paused_seconds"] += time.time() - st["paused_since"]
                        st["paused_since"] = None
                    st["status"] = "stopping"
                    self.save()
                if stopping_since is not None and time.time() - stopping_since > STOP_TIMEOUT_SECONDS:
                    self.log("stage did not exit in time, killing it")
                    signal_tree(self.proc.pid, signal.SIGKILL)
                if on_poll and time.time() - last_poll > PROGRESS_SECONDS:
                    last_poll = time.time()
                    on_poll()
        finally:
            rc = self.proc.wait()
            self.proc = None
            st["child_pid"] = None
            if st["paused_since"] is not None:
                st["paused_seconds"] += time.time() - st["paused_since"]
                st["paused_since"] = None
            if on_poll:
                on_poll()
            self.save()
        return None if stopping_since is not None else rc

    # --- stages ---
    def stage_selfplay(self, gdir):
        st, cfg = self.state, self.cfg
        shutil.copy(self.run.path(cfg["selfplay_config"]), os.path.join(gdir, "selfplay.cfg"))
        before = list_sgfs(self.run) - set(st["selfplay_files"])

        def progress():
            for path in list_sgfs(self.run) - before:
                st["selfplay_files"].setdefault(path, [0, 0])
            for path, (lines, offset) in st["selfplay_files"].items():
                if os.path.exists(path):
                    n, offset = count_lines(path, offset)
                    st["selfplay_files"][path] = [lines + n, offset]
            st["games_done"] = sum(v[0] for v in st["selfplay_files"].values())
            self.save()

        progress()
        remaining = cfg["generation"]["games"] - st["games_done"]
        if remaining <= 0:
            return True
        self.log(f"selfplay: {remaining} games ({st['games_done']} already done)")
        cmd = [self.run.path(cfg["katago"]), "selfplay", "-models-dir", "data/models",
               "-config", self.run.path(cfg["selfplay_config"]), "-output-dir", "data/selfplay",
               "-max-games-total", str(remaining)] + cfg["selfplay_args"]
        os.makedirs(os.path.join(self.run.data, "selfplay"), exist_ok=True)
        os.makedirs(os.path.join(self.run.data, "models"), exist_ok=True)
        rc = self.run_proc(cmd, self.run.dir, os.path.join(gdir, "selfplay.log"), progress)
        if rc is None:
            return None
        if rc != 0:
            return False
        if st["games_done"] < cfg["generation"]["games"]:
            # katago exits normally once it started the requested games; recount once it has written them
            progress()
        return True

    def stage_script(self, gdir, stage):
        cfg = self.cfg
        m, g = cfg["model"], cfg["generation"]
        train_dir = os.path.join(self.run.dir, "train")
        if stage == "shuffle":
            tmp = os.path.abspath(self.run.path(g["shuffle_tmp_dir"]))
            os.makedirs(tmp, exist_ok=True)
            cmd = ["bash", "shuffle.sh", "../data", tmp, str(g["shuffle_threads"]), str(m["batch_size"])] \
                + g["shuffle_args"]
        elif stage == "train":
            cmd = ["bash", "train.sh", "../data", m["training_name"], m["model_kind"], str(m["batch_size"]),
                   "main", "-lr-scale", str(m["lr_scale"]), "-samples-per-epoch", str(g["samples_per_epoch"])] \
                + m["train_args"]
        else:
            self.state["models_before_export"] = self.state["models_before_export"] or list_models(self.run)
            cmd = ["bash", "export.sh", g["export_prefix"], "../data", "0"]
        rc = self.run_proc(cmd, train_dir, os.path.join(gdir, stage + ".log"))
        if rc is None:
            return None
        if stage == "export":
            new = sorted(set(list_models(self.run)) - set(self.state["models_before_export"]))
            self.state["exported"] = new[-1] if new else None
            self.state["models_before_export"] = None
            self.log(f"exported {self.state['exported']}" if new else "WARNING: export produced no new net")
        return rc == 0

    def stage_rating(self, gdir):
        cfg, r = self.cfg, self.cfg["rating"]
        if r["batches"] == 0:
            self.log("rating: off (rating.batches = 0)")
            return True
        rate_py = self.run.rate_py(cfg)
        if rate_py is None:
            self.log("WARNING: rating skipped, rate.py not found (set rating.rate_py)")
            return True
        # rate.py wants a flat dir of NAME.bin.gz
        mdir = os.path.join(self.run.dir, "rating", "models")
        os.makedirs(mdir, exist_ok=True)
        models = list_models(self.run)
        for name in models:
            link = os.path.join(mdir, name + ".bin.gz")
            if not os.path.lexists(link):
                os.symlink(os.path.join(self.run.data, "models", name, "model.bin.gz"), link)
        if len(models) < 2:
            self.log("rating: skipped, fewer than 2 nets")
            return True
        # The newest rating.nets nets by export time (names sort by arch, not by age), all against each other
        d = os.path.join(self.run.data, "models")
        latest = sorted(models, key=lambda n: os.path.getmtime(os.path.join(d, n, "model.bin.gz")))[-r["nets"]:]
        self.log(f"rating: {len(latest)} newest nets: {', '.join(latest)}")
        cmd = [self.run.python(cfg), rate_py, "run", "--state", self.run.path(r["state"]), "--models-dir", mdir,
               "--katago", self.run.path(cfg["katago"]), "--visits", str(r["visits"]), "--games", str(r["games"]),
               "--threads", str(r["threads"]), "--batches", str(r["batches"]),
               "--match-nets", str(len(latest)), "--nets", ",".join(latest)] + r["args"]
        rc = self.run_proc(cmd, self.run.dir, os.path.join(gdir, "rating.log"))
        if rc is None:
            return None
        if rc != 0:
            self.log(f"WARNING: rating failed (rc {rc}), see {os.path.join(gdir, 'rating.log')}; continuing")
        return True

    def run_stage(self, gdir):
        stage = self.state["stage"]
        if stage == "selfplay":
            return self.stage_selfplay(gdir)
        if stage == "rating":
            return self.stage_rating(gdir)
        return self.stage_script(gdir, stage)

    # --- generation end ---
    def finish_gen(self, gdir):
        st, cfg = self.state, self.cfg
        stats = {"gen": st["gen"], "finished": now_str(), "selfplay_net": None, "exported": st["exported"]}
        stats.update(game_stats(list(st["selfplay_files"])))
        with contextlib.suppress(OSError):
            log = open(os.path.join(gdir, "selfplay.log"), errors="replace").read()
            nets = re.findall(r"(?:Found new|Loaded latest) neural net (\S+)", log)
            stats["selfplay_net"] = nets[-1] if nets else None
            rows = sum(int(x) for x in re.findall(r"Final NN rows: (\d+)", log))
            sp = st["stage_seconds"].get("selfplay")
            if rows and sp:
                stats["nn_evals_per_s"] = round(rows / sp)
        stats["seconds"] = {k: round(v) for k, v in st["stage_seconds"].items()}
        tdir = os.path.join(self.run.data, "train", cfg["model"]["training_name"])
        for kind in ("train", "val"):
            m = last_json_line(os.path.join(tdir, f"metrics_{kind}.json"))
            if m:
                stats[kind] = {k: round(m[k], 4) for k in ("p0loss", "vloss", "pacc1") if k in m}
        elo = self.rating_of(st["exported"])
        if elo:
            stats["elo"], stats["elo_err"] = elo
        with open(self.run.stats_path, "a") as f:
            f.write(json.dumps(stats) + "\n")
        write_json_atomic(os.path.join(gdir, "stats.json"), stats)
        self.log(f"gen {st['gen']} done: {stats.get('games', 0)} games, avg {stats.get('avg_turns', '-')} turns, "
                 f"exported {st['exported']}" + (f", Elo {elo[0]:+.0f} ±{elo[1]:.0f}" if elo else ""))

    def rating_of(self, net):
        cfg, r = self.cfg, self.cfg["rating"]
        rate_py = self.run.rate_py(cfg)
        if not net or r["batches"] == 0 or rate_py is None or not os.path.exists(self.run.path(r["state"])):
            return None
        try:
            out = subprocess.run([self.run.python(cfg), rate_py, "status", "--state", self.run.path(r["state"]),
                                  "--visits", str(r["visits"])], capture_output=True, text=True, timeout=300).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[0] == net:
                with contextlib.suppress(ValueError):
                    return float(parts[2]), float(parts[3])
        return None

    # --- main loop ---
    def loop(self):
        st = self.state
        st["gens_this_start"] = 0
        while True:
            self.reload_config()
            self.handle_requests()
            stage = st["stage"]
            if self.stop_now:
                raise StopNow()
            if st["pending_stop"] == "stage" or (st["pending_stop"] == "gen" and stage == "selfplay"
                                                  and st["games_done"] == 0):
                raise StopNow()
            if st["pending_pause"] == "stage" or (st["pending_pause"] == "gen" and stage == "selfplay"
                                                   and st["games_done"] == 0):
                self.idle_wait("paused", f"paused before {stage} of gen {st['gen']}")
                continue
            maxg = self.cfg["generation"]["max_generations"]
            if stage == "selfplay" and st["games_done"] == 0 and maxg and st["gens_this_start"] >= maxg:
                self.log(f"max_generations = {maxg} reached")
                raise StopNow()

            gdir = self.run.gen_dir(st["gen"])
            os.makedirs(gdir, exist_ok=True)
            if stage == "selfplay" and st["gen_started"] is None:
                st["gen_started"] = now_str()
                self.log(f"===== generation {st['gen']}")
            shutil.copy(os.path.join(self.run.dir, "run.toml"), os.path.join(gdir, f"run.{stage}.toml"))
            st["stage_started"], st["paused_seconds"], st["status"], st["message"] = time.time(), 0.0, "running", ""
            self.save()
            self.log(f"gen {st['gen']}: {stage}")

            ok = self.run_stage(gdir)
            active = time.time() - st["stage_started"] - st["paused_seconds"]
            st["stage_seconds"][stage] = st["stage_seconds"].get(stage, 0.0) + active
            st["stage_started"] = None
            if ok is None:
                self.save()
                raise StopNow()
            if not ok:
                self.idle_wait("failed", f"{stage} of gen {st['gen']} failed, see {os.path.join(gdir, stage + '.log')}")
                continue
            self.log(f"gen {st['gen']}: {stage} done in {fmt_dur(active)}")

            if stage == STAGES[-1]:
                self.finish_gen(gdir)
                st.update({"gen": st["gen"] + 1, "stage": STAGES[0], "gen_started": None, "stage_seconds": {},
                           "selfplay_files": {}, "games_done": 0, "exported": None})
                st["gens_this_start"] += 1
                if st["pending_pause"] == "gen":
                    st["pending_pause"] = "stage"
                if st["pending_stop"] == "gen":
                    st["pending_stop"] = "stage"
            else:
                st["stage"] = STAGES[STAGES.index(stage) + 1]
            self.save()

    def main(self):
        run, st = self.run, self.state
        os.makedirs(run.requests_dir, exist_ok=True)
        lock = open(run.lock_path, "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            die(f"a driver is already running (pid {st.get('driver_pid')})")
        if process_alive(st.get("child_pid")):
            die(f"a stage process from the last run is still alive (pid {st['child_pid']}); stop it first")
        for path in glob.glob(os.path.join(run.requests_dir, "*.json")):
            os.remove(path)  # requests sent while no driver ran
        self.reload_config()
        st.update({"driver_pid": os.getpid(), "child_pid": None, "status": "running", "paused_since": None,
                   "pending_pause": None, "pending_stop": None, "message": "", "resume": False})
        self.save()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self.on_signal)
        self.log(f"driver started (pid {os.getpid()}), gen {st['gen']} at {st['stage']}")
        try:
            self.loop()
        except StopNow:
            pass
        st.update({"driver_pid": None, "status": "stopped", "pending_pause": None, "pending_stop": None,
                   "message": ""})
        self.save()
        self.log(f"driver stopped; next start resumes gen {st['gen']} at {st['stage']}")


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

def driver_running(run, st):
    # The driver holds an flock on driver.lock while it runs. Unlike a pid check, this also works
    # from a shell in another pid namespace (sandbox, container), where the driver pid is not visible.
    try:
        with open(run.lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def send_request(run, cmd, when=None):
    st = read_json(run.state_path)
    if not driver_running(run, st):
        die("the driver is not running (start it with `runctl.py start`)")
    os.makedirs(run.requests_dir, exist_ok=True)
    path = os.path.join(run.requests_dir, f"{time.time():.6f}-{os.getpid()}.json")
    write_json_atomic(path, {"cmd": cmd, "when": when})
    for _ in range(50):
        time.sleep(0.1)
        if not os.path.exists(path):
            break
    else:
        print("request queued, but the driver has not picked it up yet")
    print_status(run, 0)


def print_status(run, n_gens):
    st = read_json(run.state_path)
    if st is None:
        print(f"{run.dir}: no run state yet (runctl.py start)")
        return
    running = driver_running(run, st)
    stage = st["stage"]
    print(f"run {run.dir}")
    print(f"driver: {'running, pid ' + str(st['driver_pid']) if running else 'not running'}")
    status = st["status"] if running else "stopped"
    line = f"gen {st['gen']}, stage {stage} ({STAGES.index(stage) + 1}/{len(STAGES)}): {status}"
    if running and st.get("stage_started"):
        paused = st["paused_seconds"] + (time.time() - st["paused_since"] if st.get("paused_since") else 0)
        line += f", {fmt_dur(time.time() - st['stage_started'] - paused)} active"
        if paused:
            line += f", {fmt_dur(paused)} paused"
    print(line)
    if stage == "selfplay":
        try:
            games = load_config(run.dir)["generation"]["games"]
        except Exception:
            games = "?"
        print(f"selfplay: {st['games_done']}/{games} games")
    if running and st.get("message"):
        print(f"note: {st['message']}")
    pend = [f"{k} after {st[f'pending_{k}']}" for k in ("pause", "stop") if running and st.get(f"pending_{k}")]
    if pend:
        print("pending: " + ", ".join(pend))
    print(f"newest net: {newest_model(run)}")
    if n_gens <= 0:
        return
    rows = []
    with contextlib.suppress(FileNotFoundError):
        with open(run.stats_path) as f:
            rows = [json.loads(l) for l in f if l.strip()][-n_gens:]
    if not rows:
        return
    print()
    print(f"{'gen':>4} {'net':<34} {'games':>5} {'turns':>5} {'moves':>6} {'W-B-D':>14} {'evals/s':>7} "
          f"{'selfplay':>8} {'train':>7} {'p0val':>6} {'vval':>6} {'Elo':>12}")
    for r in rows:
        sec = r.get("seconds", {})
        wbd = f"{r.get('white_wins', 0)}-{r.get('black_wins', 0)}-{r.get('draws', 0)}"
        val = r.get("val", {})
        elo = f"{r['elo']:+.0f}±{r['elo_err']:.0f}" if "elo" in r else "-"
        print(f"{r['gen']:>4} {str(r.get('exported') or '-'):<34} {r.get('games', 0):>5} "
              f"{r.get('avg_turns', '-'):>5} {r.get('avg_moves', '-'):>6} {wbd:>14} "
              f"{r.get('nn_evals_per_s', '-'):>7} {fmt_dur(sec.get('selfplay')):>8} "
              f"{fmt_dur(sum(v for k, v in sec.items() if k != 'selfplay')):>7} "
              f"{val.get('p0loss', '-'):>6} {val.get('vloss', '-'):>6} {elo:>12}")


def cmd_log(run, args):
    st = read_json(run.state_path)
    if st is None:
        die("no run state yet")
    stage = args.stage or st["stage"]
    gen = st["gen"]
    path = os.path.join(run.gen_dir(gen), stage + ".log")
    if not os.path.exists(path) and gen > 1:
        path = os.path.join(run.gen_dir(gen - 1), stage + ".log")
    if not os.path.exists(path):
        die(f"no log for {stage} yet")
    print(f"==> {path}", flush=True)
    os.execvp("tail", ["tail", "-n", str(args.lines)] + (["-F"] if args.follow else []) + [path])


def cmd_rating(run, args):
    try:
        cfg = load_config(run.dir)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
        die(f"run.toml: {e}")
    rate_py = run.rate_py(cfg)
    if rate_py is None:
        die("rate.py not found (set rating.rate_py)")
    r = cfg["rating"]
    cmd = [run.python(cfg), rate_py, args.what, "--state", run.path(r["state"]), "--visits", str(r["visits"]),
           "--models-dir", os.path.join(run.dir, "rating", "models")] + args.rest
    os.execv(cmd[0], cmd)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_dir = here if os.path.exists(os.path.join(here, "run.toml")) else os.getcwd()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=default_dir, help="run directory (default: %(default)s)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("start", help="run the loop (in tmux)")
    s = sub.add_parser("status", help="show the run state")
    s.add_argument("-n", type=int, default=10, help="generations to list (default %(default)s)")
    p = sub.add_parser("pause", help="pause now, or after the current stage/generation")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--after-stage", action="store_true")
    g.add_argument("--after-gen", action="store_true")
    sub.add_parser("resume", help="continue after a pause or a failed stage")
    p = sub.add_parser("stop", help="stop the driver after the current stage (default), now, or after the generation")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--now", action="store_true")
    g.add_argument("--after-gen", action="store_true")
    sub.add_parser("cancel", help="drop pending pauses/stops")
    p = sub.add_parser("log", help="tail a stage log")
    p.add_argument("stage", nargs="?", choices=STAGES)
    p.add_argument("-f", "--follow", action="store_true")
    p.add_argument("-n", "--lines", type=int, default=40)
    sub.add_parser("config", help="check run.toml and print the settings")
    p = sub.add_parser("rating", help="rate.py status/plot on this run's pool")
    p.add_argument("what", nargs="?", default="status", choices=["status", "plot"])
    p.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    run = Run(args.dir)
    if args.cmd != "start" and not os.path.isdir(run.dir):
        die(f"no run directory {run.dir}")
    if args.cmd == "start":
        if not os.path.exists(os.path.join(run.dir, "run.toml")):
            die(f"{run.dir}/run.toml not found")
        Driver(run).main()
    elif args.cmd == "status":
        print_status(run, args.n)
    elif args.cmd == "pause":
        send_request(run, "pause", "stage" if args.after_stage else "gen" if args.after_gen else "now")
    elif args.cmd == "resume":
        send_request(run, "resume")
    elif args.cmd == "stop":
        send_request(run, "stop", "now" if args.now else "gen" if args.after_gen else "stage")
    elif args.cmd == "cancel":
        send_request(run, "cancel")
    elif args.cmd == "log":
        cmd_log(run, args)
    elif args.cmd == "config":
        try:
            print(json.dumps(load_config(run.dir), indent=2))
        except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
            die(f"run.toml: {e}")
    elif args.cmd == "rating":
        cmd_rating(run, args)


if __name__ == "__main__":
    main()
