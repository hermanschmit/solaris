"""`AdmiralAgent` and 1-Cycle Belief-Determinized Lookahead Planner (`AdmiralSearchPlanner`)."""

import math
import os
import sys

import numpy as np
import torch

_UPSTREAM_PY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "python")
)
if _UPSTREAM_PY not in sys.path:
    sys.path.insert(0, _UPSTREAM_PY)

import belief_data as bd  # noqa: E402
from admiral_net import (  # noqa: E402
    CORE_TECH_NAMES,
    TACTICAL_KNOBS,
    AdmiralNet,
    build_admiral_inputs,
)
from belief_tracker import BeliefTracker  # noqa: E402


def _to_torch_batch(np_inputs_list: list[dict[str, np.ndarray]], device) -> dict[str, torch.Tensor]:
    keys = np_inputs_list[0].keys()
    out = {}
    for k in keys:
        stacked = np.stack([item[k] for item in np_inputs_list], axis=0)
        t = torch.from_numpy(stacked).to(device)
        out[k] = t
    return out


def decode_admiral_decision(
    static: bd.Static,
    frame: dict,
    seat: int,
    actions: dict[str, np.ndarray | int | float],
    belief_logits: np.ndarray | None = None,
    tracker: BeliefTracker | None = None,
    send_beliefs: bool = True,
) -> dict:
    """Convert sampled/greedy `AdmiralNet` action outputs into an `AdmiralDecision`
    JSON dictionary for `TacticalExecutor`."""
    S, P = static.S, static.P
    cycle = max(1, int(static.cycle))
    owner = np.asarray(frame["owner"], dtype=np.int32)
    levels = np.asarray(frame["levels"], dtype=np.float32)

    decision: dict = {}

    posture = int(actions.get("posture", 0))
    target_player = int(actions.get("target_player", 0))
    frontier_raw = actions.get("frontier", None)

    # 1. Cycle budget split [science, industry, economy, warpGate, carrierCash]
    budget = np.asarray(actions["budget"], dtype=np.float64).copy()
    budget = np.maximum(budget, 1e-4)
    if posture == 2:  # "conquer"
        budget[1] *= 1.25
        budget[4] *= 1.35
    elif posture == 4:  # "warp_surge" (late-game arterial Warp-Gates + carrier blitz)
        budget[1] *= 1.30
        budget[2] *= 0.35
        budget[3] *= 2.50
        budget[4] *= 2.50
    budget = (budget / budget.sum()).tolist()
    decision["budgetSplit"] = [round(float(x), 4) for x in budget]

    # 2. Continuous tactical knobs (+ strategic posture modulation)
    knobs = np.asarray(actions["knobs"], dtype=np.float64)
    for (name, default, scale, lo, hi), val in zip(TACTICAL_KNOBS, knobs):
        mapped = default * math.exp(scale * float(val))
        if name == "attackMargin":
            if posture == 2 or posture == 4:
                mapped *= 0.88
            elif posture == 3:  # "fortify"
                mapped *= 1.15
        elif name == "triageThreshold" and posture == 3:
            mapped *= 1.10
        mapped = min(max(mapped, lo), hi)
        decision[name] = round(mapped, 3)

    # 3. Fine-grained per-frontier-star continuous scores + posture + target empire
    has_frontier = frontier_raw is not None and np.any(np.abs(frontier_raw) > 1e-4)
    if has_frontier or posture != 0 or target_player > 0:
        desire = np.ones(S, dtype=np.float32)
        if has_frontier:
            f_vec = np.clip(np.asarray(frontier_raw, dtype=np.float32), -2.5, 2.5)
            active = np.abs(f_vec) > 1e-4
            desire[active] *= np.exp(f_vec[active])

        unowned = owner < 0
        enemy = (owner >= 0) & (owner != seat)

        if posture == 1:  # "expand"
            desire[unowned] *= 1.65
            desire[enemy] *= 0.80
        elif posture == 2 or posture == 4:  # "conquer" / "warp_surge"
            desire[enemy] *= 1.50
        elif posture == 3:  # "fortify"
            desire[enemy] *= 0.70

        if 1 <= target_player < P:
            p_order = [seat] + [q for q in range(P) if q != seat]
            t_pid = p_order[target_player]
            desire[owner == t_pid] *= 2.20
            desire[enemy & (owner != t_pid)] *= 0.75

        decision["attackDesire"] = [round(float(x), 3) for x in desire]

    # 4. Research & balanced `researchNext` fallback for mid-cycle level-ups
    r_act = int(actions["research"])
    chosen_tech = None
    if 1 <= r_act <= len(static.techs):
        chosen_tech = static.techs[r_act - 1]
        decision["research"] = chosen_tech

        # Pick lowest-level researchable core tech != chosen_tech as `researchNext`
        best_next = None
        best_lvl = 1e9
        for ti, t_name in enumerate(static.techs):
            if (
                t_name in CORE_TECH_NAMES
                and t_name in static.researchable
                and t_name != chosen_tech
            ):
                lvl_val = float(levels[seat, ti])
                if lvl_val < best_lvl:
                    best_lvl = lvl_val
                    best_next = t_name
        if best_next is not None:
            decision["researchNext"] = best_next

    # 5. Star Specialist
    s_act = int(actions["spec"])
    st_act = int(actions["spec_star"])
    if s_act > 0 and 0 <= st_act < S:
        decision["hire"] = [{"star": st_act, "specialist": s_act}]

    # 6. Conservation-constrained hidden ships & industry beliefs
    if send_beliefs and tracker is not None:
        ship_l = belief_logits[:, 0] if belief_logits is not None else None
        ind_l = belief_logits[:, 2] if belief_logits is not None else None
        decision["beliefs"] = tracker.executor_beliefs(
            frame, learned_ship_logits=ship_l, learned_ind_logits=ind_l
        )

    return decision


HEAD_MIX_KEYS = ("spatial", "budget", "knobs", "macro", "fog")
_SHORT_KEY_MAP = {
    "s": "spatial",
    "spatial": "spatial",
    "b": "budget",
    "budget": "budget",
    "k": "knobs",
    "knobs": "knobs",
    "m": "macro",
    "macro": "macro",
    "f": "fog",
    "fog": "fog",
    "belief": "fog",
}


def parse_head_mix(spec: str | dict | None) -> dict[str, str]:
    """Parse a 5-gene head-mix specification for `(Model A, Model B)`.

    Supported formats:
    - Positional 5-part shorthand `S-B-K-M-F`: e.g. `"A-B-B-B-AB"` or `"A-A-B-A-AB"`
    - Key-value pairs (unspecified genes default to `A`, except `fog` -> `AB`):
      e.g. `"spatial=A,budget=B,knobs=B,macro=B,fog=AB"` or `"B=B,K=B"`
    Allowed values:
    - `spatial`, `macro`: `"A"` or `"B"`
    - `budget`, `knobs`, `fog`: `"A"`, `"B"`, or `"AB"` (50/50 average)
    """
    out = {
        "spatial": "A",
        "budget": "A",
        "knobs": "A",
        "macro": "A",
        "fog": "AB",
    }
    if spec is None:
        return out
    if isinstance(spec, dict):
        items = list(spec.items())
    else:
        raw = str(spec).strip()
        if not raw:
            return out
        if "=" not in raw and "-" in raw:
            parts = [p.strip().upper() for p in raw.split("-") if p.strip()]
            if len(parts) != 5:
                raise ValueError(
                    f"Positional head-mix '{spec}' must have 5 parts S-B-K-M-F (e.g. 'A-B-B-B-AB')."
                )
            items = list(zip(HEAD_MIX_KEYS, parts))
        else:
            items = []
            for tok in raw.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "=" not in tok:
                    raise ValueError(
                        f"Invalid head-mix token '{tok}' in '{spec}' (expected key=A|B|AB or S-B-K-M-F)."
                    )
                k, v = tok.split("=", 1)
                items.append((k.strip(), v.strip()))

    for k_raw, v_raw in items:
        key = _SHORT_KEY_MAP.get(str(k_raw).lower())
        if key is None:
            raise ValueError(f"Unknown head-mix gene '{k_raw}' (expected spatial/budget/knobs/macro/fog).")
        val = str(v_raw).upper()
        allowed = ("A", "B") if key in ("spatial", "macro") else ("A", "B", "AB")
        if val not in allowed:
            raise ValueError(f"Invalid value '{v_raw}' for gene '{key}' (allowed: {allowed}).")
        out[key] = val
    return out


def format_head_mix(mix: dict[str, str]) -> str:
    return "-".join(mix[k] for k in HEAD_MIX_KEYS)


def mix_admiral_outputs(
    act_a: dict[str, np.ndarray],
    belief_a: np.ndarray | None,
    act_b: dict[str, np.ndarray],
    belief_b: np.ndarray | None,
    mix: dict[str, str],
    res_logits_a: np.ndarray | None = None,
    res_logits_b: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, np.ndarray | None]:
    """Combine raw action dicts, belief logits, and optional research logits
    from Model A and Model B according to `mix`."""
    act_out: dict[str, np.ndarray] = {}

    # 1. Spatial (`posture`, `target_player`, `frontier`)
    sp_src = act_b if mix["spatial"] == "B" else act_a
    for k in ("posture", "target_player", "frontier"):
        if k in sp_src:
            act_out[k] = sp_src[k]

    # 2. Budget (`budget`)
    b_mode = mix["budget"]
    if b_mode == "B":
        act_out["budget"] = act_b["budget"]
    elif b_mode == "AB":
        b_avg = 0.5 * np.asarray(act_a["budget"], dtype=np.float64) + 0.5 * np.asarray(
            act_b["budget"], dtype=np.float64
        )
        b_sum = float(b_avg.sum())
        act_out["budget"] = (b_avg / b_sum if b_sum > 0 else b_avg).astype(np.float32)
    else:
        act_out["budget"] = act_a["budget"]

    # 3. Knobs (`knobs`)
    k_mode = mix["knobs"]
    if k_mode == "B":
        act_out["knobs"] = act_b["knobs"]
    elif k_mode == "AB":
        act_out["knobs"] = (
            0.5 * np.asarray(act_a["knobs"], dtype=np.float32)
            + 0.5 * np.asarray(act_b["knobs"], dtype=np.float32)
        )
    else:
        act_out["knobs"] = act_a["knobs"]

    # 4. Macro (`research`, `spec`, `spec_star`)
    m_src = act_b if mix["macro"] == "B" else act_a
    for k in ("research", "spec", "spec_star"):
        if k in m_src:
            act_out[k] = m_src[k]

    res_logits_out = res_logits_b if mix["macro"] == "B" else res_logits_a

    # 5. Fog / Belief (`belief_logits`)
    f_mode = mix["fog"]
    if f_mode == "B":
        belief_out = belief_b
    elif f_mode == "AB" and belief_a is not None and belief_b is not None:
        belief_out = 0.5 * belief_a + 0.5 * belief_b
    else:
        belief_out = belief_a

    return act_out, belief_out, res_logits_out


class AdmiralAgent:
    """Stateful per-game wrapper managing `BeliefTracker`s across seats and
    producing `AdmiralDecision`s (+ optional rollout training records or
    decision-space head mixing with a secondary `model_b`)."""

    def __init__(
        self,
        model: AdmiralNet,
        static: bd.Static,
        sample: bool = False,
        temperature: float = 1.0,
        send_beliefs: bool = True,
        device: str | torch.device = "cpu",
        model_b: AdmiralNet | None = None,
        head_mix: str | dict | None = None,
        build_inputs_fn=None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.model_b = model_b.to(self.device) if model_b is not None else None
        if self.model_b is not None:
            self.model_b.eval()
        self.head_mix = parse_head_mix(head_mix) if self.model_b is not None else None
        self.static = static
        self.sample = bool(sample)
        self.temperature = float(temperature)
        self.send_beliefs = bool(send_beliefs)
        self.build_inputs_fn = build_inputs_fn or build_admiral_inputs
        self.trackers: dict[int, BeliefTracker] = {}

    def tracker_for(self, seat: int) -> BeliefTracker:
        seat = int(seat)
        if seat not in self.trackers:
            self.trackers[seat] = BeliefTracker(self.static, seat)
        return self.trackers[seat]

    @torch.no_grad()
    def decide(
        self, obs: dict, seat: int, record_step: bool = False
    ) -> tuple[dict, dict | None]:
        seat = int(seat)
        tracker = self.tracker_for(seat)
        frame = obs["frame"]
        own_facts = obs.get("ownFacts")
        ticks_to_end = obs.get("ticksToEnd")

        np_in = self.build_inputs_fn(
            self.static,
            frame,
            seat,
            own_facts=own_facts,
            tracker=tracker,
            ticks_to_end=ticks_to_end,
        )
        batch = _to_torch_batch([np_in], self.device)
        res = self.model.act_or_evaluate(
            batch, sample=self.sample, temperature=self.temperature
        )

        act_np = {
            k: v[0].detach().cpu().numpy() for k, v in res["actions"].items()
        }
        belief_np = (
            res["policy_out"]["belief_logits"][0].detach().cpu().numpy()
        )

        if self.model_b is not None and self.head_mix is not None:
            res_b = self.model_b.act_or_evaluate(
                batch, sample=self.sample, temperature=self.temperature
            )
            act_b = {
                k: v[0].detach().cpu().numpy()
                for k, v in res_b["actions"].items()
            }
            belief_b = (
                res_b["policy_out"]["belief_logits"][0].detach().cpu().numpy()
            )
            act_np, belief_np, _ = mix_admiral_outputs(
                act_np, belief_np, act_b, belief_b, self.head_mix
            )

        decision = decode_admiral_decision(
            self.static,
            frame,
            seat,
            act_np,
            belief_logits=belief_np,
            tracker=tracker,
            send_beliefs=self.send_beliefs,
        )

        if not record_step:
            return decision, None

        rec = {
            "inputs": np_in,
            "act": act_np,
            "logp": float(res["logp"][0].item()),
            "logp_groups": {
                k: float(v[0].item()) for k, v in res["logp_groups"].items()
            },
            "logp_parts": {
                k: v[0].detach().cpu().numpy().astype(np.float32)
                for k, v in res["logp_parts"].items()
            },
        }
        return decision, rec


class AdmiralSearchPlanner:
    """1-Cycle Fog-Legal Belief-Determinized Lookahead Planner."""

    def __init__(
        self,
        model_or_agent: AdmiralAgent,
        n_plans: int = 4,
        n_worlds: int = 2,
        lookahead_ticks: int | None = None,
        sample_temperature: float = 0.85,
        structured_plans: bool = False,
        greedy_bonus: float = 0.0,
    ):
        self.agent = model_or_agent
        self.n_plans = max(2, int(n_plans))
        self.n_worlds = max(1, int(n_worlds))
        self.lookahead_ticks = lookahead_ticks
        self.sample_temperature = float(sample_temperature)
        self.structured_plans = bool(structured_plans)
        self.greedy_bonus = float(greedy_bonus)

    @staticmethod
    def _perturb_plan(base_plan: dict, mode: str) -> dict:
        plan = dict(base_plan)
        if mode == "strike":
            if "attackDesire" in plan and plan["attackDesire"] is not None:
                plan["attackDesire"] = [float(x) * 1.30 for x in plan["attackDesire"]]
            if "attackMargin" in plan and plan["attackMargin"] is not None:
                plan["attackMargin"] = max(1.15, float(plan["attackMargin"]) * 0.88)
            if "budgetSplit" in plan and plan["budgetSplit"] is not None and len(plan["budgetSplit"]) == 5:
                b = list(map(float, plan["budgetSplit"]))
                b[1] += 0.05  # industry
                b[3] += 0.04  # warpGate
                s = sum(b) or 1.0
                plan["budgetSplit"] = [x / s for x in b]
        elif mode == "eco_fortify":
            if "garrisonTarget" in plan and plan["garrisonTarget"] is not None:
                plan["garrisonTarget"] = [float(x) * 1.30 for x in plan["garrisonTarget"]]
            if "attackMargin" in plan and plan["attackMargin"] is not None:
                plan["attackMargin"] = min(4.5, float(plan["attackMargin"]) * 1.15)
            if "budgetSplit" in plan and plan["budgetSplit"] is not None and len(plan["budgetSplit"]) == 5:
                b = list(map(float, plan["budgetSplit"]))
                b[0] += 0.04  # science
                b[2] += 0.05  # economy
                s = sum(b) or 1.0
                plan["budgetSplit"] = [x / s for x in b]
        return plan

    @torch.no_grad()
    def decide(self, env, obs: dict, seat: int, seed: int = 1) -> dict:
        seat = int(seat)
        static = self.agent.static
        cycle = max(1, int(static.cycle))
        tick = int(obs["tick"])

        pre_start = bool(getattr(env, "pre_start_orders", False))
        is_search_tick = (
            (tick == 0 or (tick > 1 and tick % cycle == 1))
            if pre_start
            else (tick % cycle == 1)
        )
        if not is_search_tick:
            return self.agent.decide(obs, seat, record_step=False)[0]

        tracker = self.agent.tracker_for(seat)
        frame = obs["frame"]
        own_facts = obs.get("ownFacts")
        ticks_to_end = obs.get("ticksToEnd")

        np_in = build_admiral_inputs(
            static,
            frame,
            seat,
            own_facts=own_facts,
            tracker=tracker,
            ticks_to_end=ticks_to_end,
        )
        batch_1 = _to_torch_batch([np_in], self.agent.device)

        greedy_res = self.agent.model.act_or_evaluate(batch_1, sample=False)
        belief_np = (
            greedy_res["policy_out"]["belief_logits"][0].detach().cpu().numpy()
        )
        act_0 = {
            k: v[0].detach().cpu().numpy() for k, v in greedy_res["actions"].items()
        }

        has_b = self.agent.model_b is not None and self.agent.head_mix is not None
        if has_b:
            greedy_b = self.agent.model_b.act_or_evaluate(batch_1, sample=False)
            belief_b = (
                greedy_b["policy_out"]["belief_logits"][0].detach().cpu().numpy()
            )
            act_0_b = {
                k: v[0].detach().cpu().numpy()
                for k, v in greedy_b["actions"].items()
            }
            act_0, belief_np, _ = mix_admiral_outputs(
                act_0, belief_np, act_0_b, belief_b, self.agent.head_mix
            )

        base_plan = decode_admiral_decision(
            static,
            frame,
            seat,
            act_0,
            belief_logits=belief_np,
            tracker=tracker,
            send_beliefs=self.agent.send_beliefs,
        )
        plans = [base_plan]

        if self.structured_plans and self.n_plans >= 3:
            plans.append(self._perturb_plan(base_plan, "strike"))
            plans.append(self._perturb_plan(base_plan, "eco_fortify"))

        n_extra = self.n_plans - len(plans)
        if n_extra > 0:
            batch_m = _to_torch_batch([np_in] * n_extra, self.agent.device)
            samp_res = self.agent.model.act_or_evaluate(
                batch_m, sample=True, temperature=self.sample_temperature
            )
            samp_b = (
                self.agent.model_b.act_or_evaluate(
                    batch_m, sample=True, temperature=self.sample_temperature
                )
                if has_b
                else None
            )
            for m in range(n_extra):
                cand_a = {
                    k: v[m].detach().cpu().numpy()
                    for k, v in samp_res["actions"].items()
                }
                if has_b and samp_b is not None:
                    cand_b = {
                        k: v[m].detach().cpu().numpy()
                        for k, v in samp_b["actions"].items()
                    }
                    cand_a, _, _ = mix_admiral_outputs(
                        cand_a, None, cand_b, None, self.agent.head_mix
                    )
                plans.append(
                    decode_admiral_decision(
                        static,
                        frame,
                        seat,
                        cand_a,
                        belief_logits=belief_np,
                        tracker=tracker,
                        send_beliefs=self.agent.send_beliefs,
                    )
                )

        rng = np.random.default_rng(int(seed) * 1009 + tick * 37 + seat)
        worlds = tracker.sample_belief_worlds(
            frame,
            k_worlds=self.n_worlds,
            rng=rng,
            learned_ship_logits=belief_np[:, 0],
            learned_ind_logits=belief_np[:, 2],
        )

        horizon = (
            int(self.lookahead_ticks)
            if self.lookahead_ticks is not None
            else cycle
        )
        rollouts = env.lookahead_admiral(
            seat, plans, worlds, ticks=horizon, seed=int(seed) + tick
        )

        leaf_inputs = []
        leaf_share = []
        for m in range(len(plans)):
            for wi in range(len(worlds)):
                leaf = rollouts[m][wi]
                lf_frame = leaf["frame"]
                lf_own = leaf["ownFacts"]
                rem_end = (
                    max(0, int(ticks_to_end) - horizon)
                    if ticks_to_end is not None
                    else None
                )
                leaf_inputs.append(
                    build_admiral_inputs(
                        static,
                        lf_frame,
                        seat,
                        own_facts=lf_own,
                        tracker=None,
                        ticks_to_end=rem_end,
                    )
                )
                players = leaf["players"]
                tot_stars = max(1, sum(p["stars"] for p in players))
                tot_ships = max(1, sum(p["ships"] for p in players))
                me = players[seat]
                share = (
                    0.6 * (me["stars"] / tot_stars)
                    + 0.4 * (me["ships"] / tot_ships)
                    - (1.0 if me["defeated"] else 0.0)
                )
                leaf_share.append(share)

        leaf_batch = _to_torch_batch(leaf_inputs, self.agent.device)
        leaf_out = self.agent.model.forward_policy(leaf_batch)
        fog_vals = leaf_out["fog_value"].detach().cpu().numpy()
        if has_b:
            leaf_out_b = self.agent.model_b.forward_policy(leaf_batch)
            fog_vals = 0.5 * fog_vals + 0.5 * leaf_out_b["fog_value"].detach().cpu().numpy()
        combined = fog_vals + 0.25 * np.asarray(leaf_share, dtype=np.float32)
        scores = combined.reshape(len(plans), len(worlds)).mean(axis=1)
        scores[0] += self.greedy_bonus

        best_idx = int(np.argmax(scores))
        return plans[best_idx]
