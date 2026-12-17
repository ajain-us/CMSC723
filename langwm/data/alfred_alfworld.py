"""Align ALFRED image trajectories with ALFWorld (TextWorld) symbolic state.

Why replay instead of using ALFWorld's own expert plan?
    ALFWorld's planner often solves the same task with a *different* plan than
    the ALFRED demonstration (e.g. it picks up "mug 1" from the coffee machine
    while the ALFRED video picks a mug off the counter). Text produced by that
    plan would not match the frames. So we take ALFRED's own high-level plan
    (``traj_data["plan"]["high_pddl"]``), translate every step into a TextWorld
    command that refers to the *same object ids*, and execute it in the
    ALFWorld game built for that exact trajectory (``game.tw-pddl``).

Object ids: ALFRED ids like ``Mug|+03.05|+00.97|+00.59`` appear in the PDDL
problem as ``mug_bar__plus_03_dot_05_bar__plus_00_dot_97_bar__plus_00_dot_59``
and ALFWorld displays them as ``mug 1``. ``mangle`` does the first mapping and
the AlfredDemangler wrapper gives us the second.

Output: one ``Transition`` per ALFRED high-level action (GotoLocation,
PickupObject, PutObject, Heat/Cool/Clean/Toggle/SliceObject), with
before/after facts, frame names and text.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any

from .verbalize import describe_delta, describe_state, fact_diff

KEEP_PREDS = {"inreceptacle", "holds", "opened", "ishot", "iscool", "isclean", "ison", "istoggled", "issliced"}
INTERACT_ACTIONS = {"PickupObject", "PutObject", "HeatObject", "CoolObject", "CleanObject",
                    "ToggleObject", "SliceObject"}


class AlignmentError(RuntimeError):
    pass


def mangle(alfred_id: str) -> str:
    table = {"|": "_bar_", "+": "_plus_", "-": "_minus_", ".": "_dot_", ",": "_comma_"}
    return "".join(table.get(c, c) for c in alfred_id).lower()


@dataclass
class Transition:
    id: str
    split: str
    traj: str                 # "<task_folder>/<trial_id>"
    high_idx: int
    action: str               # ALFRED discrete action, e.g. "PickupObject"
    action_args: list[str]    # ALFRED discrete args, e.g. ["mug"]
    action_type: str          # "nav" | "interact"
    commands: list[str]       # TextWorld commands executed for this step
    command: str              # the main command (readable action string)
    instruction: str          # human-written step instruction (ALFRED high_desc)
    frame_t: str
    frame_tp1: str
    facts_t: list = field(default_factory=list)
    facts_tp1: list = field(default_factory=list)
    delta_added: list = field(default_factory=list)
    delta_removed: list = field(default_factory=list)
    state_text_t: str = ""
    state_text_tp1: str = ""
    global_text_t: str = ""
    global_text_tp1: str = ""
    delta_text: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
class TWReplayer:
    """Thin wrapper around a TextWorld PDDL env for one ALFWorld game."""

    def __init__(self, game_file: str):
        import textworld
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

        infos = textworld.EnvInfos(facts=True, admissible_commands=True, feedback=True, won=True)
        self.env = AlfredDemangler(textworld.start(game_file, infos))
        self.env.load(game_file)
        self.state = self.env.reset()
        self.names = {i.id: i.name for i in self.env._entity_infos.values()}
        self.cur_recep: str | None = None
        static = [self._fact(p) for p in self.state.facts]
        self.openable = sorted({f[1] for f in static if f[0] == "openable"})
        # receptacles are fixed in place: location -> receptacles there
        self.recep_at: dict[str, list[str]] = {}
        for f in static:
            if f[0] == "receptacleatlocation":
                self.recep_at.setdefault(f[2], []).append(f[1])

    @staticmethod
    def _fact(p) -> tuple:
        return (p.name, *[n.strip() for n in p.names])

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass

    def name(self, alfred_id: str) -> str:
        key = mangle(alfred_id)
        if key not in self.names:
            raise AlignmentError(f"object id {alfred_id} not in game")
        return self.names[key]

    def facts(self) -> list[tuple]:
        out = []
        for p in self.state.facts:
            f = self._fact(p)
            if f[0] not in KEEP_PREDS:
                continue
            if f[0] == "holds":
                f = ("holds", f[2])  # drop the agent argument
            elif f[0] == "istoggled":
                f = ("ison", f[1])   # ALFWorld's "use X" only sets istoggled
            out.append(f)
        if self.cur_recep is not None:
            out.append(("agentat", self.cur_recep))
        return sorted(set(out))

    def container_of(self, obj: str) -> str | None:
        for f in self.facts():
            if f[0] == "inreceptacle" and f[1] == obj:
                return f[2]
        # fallback: object not "in" anything (e.g. inside a receptacle object);
        # use a receptacle that shares its location
        for p in self.state.facts:
            f = self._fact(p)
            if f[0] == "objectatlocation" and f[1] == obj and self.recep_at.get(f[2]):
                return sorted(self.recep_at[f[2]])[0]
        return None

    def held(self) -> str | None:
        return next((f[1] for f in self.facts() if f[0] == "holds"), None)

    def step(self, cmd: str) -> bool:
        if cmd not in self.state.admissible_commands:
            return False
        self.state, _, _ = self.env.step(cmd)
        if cmd.startswith("go to "):
            self.cur_recep = cmd[len("go to "):]
        return True

    def try_with_open(self, cmd: str, recep: str | None) -> list[str]:
        """Run ``cmd``; if not admissible and ``recep`` is closed, open it first."""
        if self.step(cmd):
            return [cmd]
        if recep and self.step(f"open {recep}") and self.step(cmd):
            return [f"open {recep}", cmd]
        raise AlignmentError(f"command not admissible: {cmd!r} (at {self.cur_recep})")


def _goto_target(tw: TWReplayer, plan: list[dict], k: int) -> str:
    """Pick the receptacle a GotoLocation should go to by looking at the next action."""
    for h in plan[k + 1:]:
        a = h["planner_action"]
        kind = a["action"]
        if kind == "GotoLocation":
            continue
        if kind in ("PickupObject", "SliceObject", "ToggleObject"):
            r = tw.container_of(tw.name(a["objectId"]))
            if r is None:
                raise AlignmentError(f"cannot find container of {a['objectId']}")
            return r
        if kind == "PutObject":
            return tw.name(a["receptacleObjectId"])
        if kind in ("HeatObject", "CoolObject", "CleanObject"):
            return tw.name(a["objectId"])
        break
    raise AlignmentError("GotoLocation without a following interaction")


def _translate_and_run(tw: TWReplayer, plan: list[dict], k: int) -> list[str]:
    a = plan[k]["planner_action"]
    kind = a["action"]
    if kind == "GotoLocation":
        tgt = _goto_target(tw, plan, k)
        if tw.cur_recep == tgt:
            tw.noop_cmd = f"go to {tgt}"
            return []  # already there: a no-op in text space
        if not tw.step(f"go to {tgt}"):
            raise AlignmentError(f"cannot go to {tgt}")
        return [f"go to {tgt}"]
    if kind == "PickupObject":
        o = tw.name(a["objectId"])
        r = tw.container_of(o)
        return tw.try_with_open(f"take {o} from {r}", r)
    if kind == "PutObject":
        o, r = tw.name(a["objectId"]), tw.name(a["receptacleObjectId"])
        return tw.try_with_open(f"move {o} to {r}", r)
    if kind in ("HeatObject", "CoolObject"):
        o, r = tw.held(), tw.name(a["objectId"])
        verb = "heat" if kind == "HeatObject" else "cool"
        return tw.try_with_open(f"{verb} {o} with {r}", r)
    if kind == "CleanObject":
        o, r = tw.name(a["cleanObjectId"]), tw.name(a["objectId"])
        return tw.try_with_open(f"clean {o} with {r}", None)
    if kind == "ToggleObject":
        return tw.try_with_open(f"use {tw.name(a['objectId'])}", None)
    if kind == "SliceObject":
        o, knife = tw.name(a["objectId"]), tw.held()
        return tw.try_with_open(f"slice {o} with {knife}", None)
    raise AlignmentError(f"unsupported action {kind}")


def frames_by_high_idx(traj: dict) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for im in traj.get("images", []):
        out.setdefault(im["high_idx"], []).append(im["image_name"])
    return out


def align_trajectory(traj_dir: str, split: str) -> list[Transition]:
    """Replay one ALFRED trajectory in ALFWorld and emit aligned transitions."""
    traj = json.load(open(os.path.join(traj_dir, "traj_data.json")))
    game = os.path.join(traj_dir, "game.tw-pddl")
    tw = TWReplayer(game)
    try:
        return _align(tw, traj, traj_dir, split)
    finally:
        tw.close()  # the PDDL backend holds temp files open until closed


def _align(tw: TWReplayer, traj: dict, traj_dir: str, split: str) -> list[Transition]:
    plan = traj["plan"]["high_pddl"]
    frames = frames_by_high_idx(traj)
    anns = traj.get("turk_annotations", {}).get("anns", [])
    descs = anns[0]["high_descs"] if anns else []
    traj_key = "/".join(os.path.normpath(traj_dir).split(os.sep)[-2:])

    out: list[Transition] = []
    for k, h in enumerate(plan):
        kind = h["planner_action"]["action"]
        if kind == "End":
            break
        before = tw.facts()
        tw.noop_cmd = "look"
        cmds = _translate_and_run(tw, plan, k)
        after = tw.facts()
        if k not in frames:
            raise AlignmentError(f"no frames for high_idx {k}")
        f_t = frames[k][0]
        f_tp1 = frames[k + 1][0] if (k + 1) in frames else frames[k][-1]
        added, removed = fact_diff(before, after)
        out.append(Transition(
            id=f"{traj_key}#{k}", split=split, traj=traj_key, high_idx=k,
            action=h["discrete_action"]["action"], action_args=list(h["discrete_action"]["args"]),
            action_type="interact" if kind in INTERACT_ACTIONS else "nav",
            commands=cmds, command=cmds[-1] if cmds else tw.noop_cmd,
            instruction=descs[k] if k < len(descs) else "",
            frame_t=f_t, frame_tp1=f_tp1,
            facts_t=[list(f) for f in before], facts_tp1=[list(f) for f in after],
            delta_added=[list(f) for f in added], delta_removed=[list(f) for f in removed],
            state_text_t=describe_state(before, "local", tw.openable),
            state_text_tp1=describe_state(after, "local", tw.openable),
            global_text_t=describe_state(before, "global"),
            global_text_tp1=describe_state(after, "global"),
            delta_text=describe_delta(before, after),
        ))
    return out
