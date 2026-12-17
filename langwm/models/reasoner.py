"""Reasoner (frozen LLM): (scene text s_t, action a_t) -> change description delta_t.

Backends
    oracle : returns the ground-truth ALFWorld delta (upper bound; used to train
             the Delta encoder / Predictor first, schedule step 3)
    none   : returns "" (ablation: is the text doing any work?)
    hf     : Hugging Face transformers generate()
    vllm   : vLLM offline batch inference (much faster for 7B+ models)

The prompt asks the model to describe ONLY what changes, using the same
sentence templates as ``langwm.data.verbalize.describe_delta`` so its output
can be parsed and scored with fact-level F1.
"""
from __future__ import annotations

from typing import Sequence

SYSTEM_PROMPT = """You are the reasoning module of a household world model.
You are given a description of what the agent currently sees and an action it takes.
Describe ONLY what changes in the world because of the action. Do not repeat unchanged facts.
Use short sentences in exactly these forms:
- You move from the A to the B.
- You pick up the X from the A.
- You put the X in the A.   (or: on the A)
- The X is now open. / The X is now closed.
- The X is now hot. / cold. / clean. / on. / sliced.
If nothing changes, answer: Nothing changes.
Answer with the change sentences only."""

# v2 (added after the first Windows run): with v1 and the first-trajectory shots, Qwen2.5-3B answered
# "Nothing changes." on ~42% of transitions (correct <1% of the time) and sometimes wrote "in/on"
# literally. v2 spells out each template, says which actions change what, and makes "Nothing
# changes." a last resort. Chosen on a held-out slice of *train*, not on the validation splits.
SYSTEM_PROMPT_V2 = """You are the reasoning module of a household world model.
You are given a description of what the agent currently sees and an action it takes.
Describe ONLY what changes in the world because of the action. Do not repeat unchanged facts.
Use short sentences in exactly these forms:
- You move from the A to the B.   (A is where you are now; write "You move to the B." if you are in the middle of the room)
- You pick up the X from the A.
- You put the X in the A.   or   You put the X on the A.   (write exactly one of "in" / "on")
- The X is now open.   /   The X is now closed.
- The X is now hot.   /   The X is now cold.   /   The X is now clean.   /   The X is now on.   /   The X is now sliced.
Almost every action changes something: "go to" always moves you, "take" picks something up,
"move X to" puts X down, "heat/cool/clean X with" makes X hot/cold/clean, "use" turns a device on.
Opening a closed container to take from or put into it is also a change.
Answer with the change sentences only. Write "Nothing changes." only if the action has no effect at all."""

SYSTEM_PROMPTS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2}


def user_message(state_text: str, action: str) -> str:
    return f"Scene: {state_text}\nAction: {action}\nChanges:"


def pick_few_shots(transitions: Sequence[dict], n: int, strategy: str = "first") -> list[dict]:
    """One example per ALFRED action type (deterministic), up to n.

    first: the first example of each action type in file order (v1).
    rich : for each action type, among its first 50 examples, the one whose delta has the most
           facts (so the shots show the full templates, e.g. "You move from the A to the B.").
    """
    if strategy == "first":
        seen, shots = set(), []
        for t in transitions:
            if t["action"] in seen or t["delta_text"] == "Nothing changes.":
                continue
            seen.add(t["action"])
            shots.append(t)
            if len(shots) >= n:
                break
        return shots
    if strategy != "rich":
        raise ValueError(strategy)
    cands: dict[str, list[dict]] = {}
    for t in transitions:
        if t["delta_text"] != "Nothing changes." and len(cands.setdefault(t["action"], [])) < 50:
            cands[t["action"]].append(t)
    shots = [max(v, key=lambda t: len(t["delta_added"]) + len(t["delta_removed"])) for v in cands.values()]
    return shots[:n]


def build_messages(state_text: str, action: str, shots: Sequence[dict], prompt: str = "v1") -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPTS[prompt]}]
    for s in shots:
        msgs.append({"role": "user", "content": user_message(s["state_text_t"], s["command"])})
        msgs.append({"role": "assistant", "content": s["delta_text"]})
    msgs.append({"role": "user", "content": user_message(state_text, action)})
    return msgs


def clean_output(text: str) -> str:
    text = text.strip().split("\n\n")[0]
    lines = [ln.strip("-* ").strip() for ln in text.splitlines() if ln.strip()]
    return " ".join(lines) if lines else "Nothing changes."


class Reasoner:
    def __init__(self, backend: str = "oracle", model: str | None = None, shots: Sequence[dict] = (),
                 max_new_tokens: int = 64, temperature: float = 0.0, save_hidden: bool = False,
                 prompt: str = "v1"):
        self.backend, self.shots, self.prompt = backend, list(shots), prompt
        self.max_new_tokens, self.temperature, self.save_hidden = max_new_tokens, temperature, save_hidden
        if backend == "hf":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.lm = AutoModelForCausalLM.from_pretrained(
                model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None).eval()
        elif backend == "vllm":
            from vllm import LLM, SamplingParams

            self.llm = LLM(model=model, gpu_memory_utilization=0.85, max_model_len=4096)
            self.params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
        elif backend not in ("oracle", "none"):
            raise ValueError(backend)

    def __call__(self, batch: Sequence[dict], state_texts: Sequence[str] | None = None):
        """batch: transition dicts. state_texts overrides t["state_text_t"] (e.g. Describer output).

        Returns (deltas: list[str], hidden: Tensor | None)."""
        states = list(state_texts) if state_texts is not None else [t["state_text_t"] for t in batch]
        if self.backend == "oracle":
            return [t["delta_text"] for t in batch], None
        if self.backend == "none":
            return ["" for _ in batch], None
        msgs = [build_messages(s, t["command"], self.shots, self.prompt) for s, t in zip(states, batch)]
        if self.backend == "vllm":
            outs = self.llm.chat(msgs, self.params, use_tqdm=False)
            return [clean_output(o.outputs[0].text) for o in outs], None
        return self._hf_generate(msgs)

    def _hf_generate(self, msgs):
        import torch

        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.lm.device)
        with torch.no_grad():
            gen = self.lm.generate(**enc, max_new_tokens=self.max_new_tokens,
                                   do_sample=self.temperature > 0, temperature=self.temperature or None,
                                   pad_token_id=self.tok.pad_token_id)
            hidden = None
            if self.save_hidden:
                # "ThinkJEPA-style" baseline: the LLM's final-layer state at the last
                # prompt token, i.e. its internal summary before it writes any text.
                h = self.lm(**enc, output_hidden_states=True).hidden_states[-1]
                hidden = h[:, -1].float().cpu()
        texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [clean_output(t) for t in texts], hidden
