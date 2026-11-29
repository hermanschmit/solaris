"""Play games with the commander and record them for training.

    python3 commander_rollout.py <out_dir> [games] [first_seed] [workers] [seats] [belief.pt] [commander.pt]

Each game puts the commander in `seats` random seats (3 by default, 1 in
1v1; see presets.py) under fog of war, against the built-in AI in the rest,
and samples its decisions so training can learn from what it tried. Per decision it records the
policy's inputs (the seat's view only), what it chose and how likely that
was, and the critic's inputs (the true state). At the end it records each
seat's placement and the reward:

  reward = 1 for a win down to -1 for first out, by placement, plus a small
  bonus each cycle for the share of all stars the seat holds and its share
  of all ships (so trading ships evenly earns nothing, and losing them
  costs).

Games run in parallel, one per worker process, and each writes
<out_dir>/r<seed>.npz. A commander checkpoint, when given, is the policy
being trained; otherwise it starts from scratch (which plays exactly like
the built-in AI, give or take the sampling). The belief model, when given,
initializes its star encoding.
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import belief_data as bd
import commander as cm
import presets
from solaris_env import SolarisEnv

STAR_SHARE_BONUS = 0.02  # per cycle, times the seat's share of all stars
SHIP_SHARE_BONUS = presets.PRESET["ship_share_bonus"]  # times the seat's share of all ships


def placement_reward(place, players):
    return 1.0 - 2.0 * (place - 1) / (players - 1)


def placements(standings):
    key = lambda p: (standings["winner"] != p["seat"], p["defeated"], -p["stars"])
    order = sorted(standings["players"], key=key)
    return {p["seat"]: i + 1 for i, p in enumerate(order)}


def build_model(n_techs, belief=None, checkpoint=None):
    model = cm.Commander(n_techs)
    if belief:
        model.load_belief(belief)
    if checkpoint:
        load_commander(model, torch.load(checkpoint, map_location="cpu")["model"])
    return model


def load_commander(model, state):
    """Load a commander's weights. Heads added since the checkpoint was
    saved keep their starting weights, which leave the built-in AI's
    choices alone."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    new_heads = ("plan_head.", "specialist_head.", "specialist_star_head.", "posture_head.",
                 "target_head.", "no_target_head.", "strategy_order_head.",
                 "fleet_head.", "credits_head.", "order_ships_head.", "quality_head.",
                 "end_head.", "critic_end_head.")
    if unexpected or any(not k.startswith(new_heads) for k in missing):
        raise ValueError(f"Checkpoint does not fit: missing {missing}, unexpected {unexpected}")


def observe(env, agent, seat, truth_frame=False):
    """The seat's observation, with the frames only when the agent will
    decide on it (not when it holds its order weights)."""
    if getattr(env, "cycle_only", False):  # every wake-up is a decision
        return env.observe(seat, frame=True, truth_frame=truth_frame)
    obs = env.observe(seat)
    if agent.wants_frame(obs, seat):
        obs = env.observe(seat, frame=True, truth_frame=truth_frame)
    return obs


def _load_admiral_runtime():
    """Lazily import Admiral's Python runtime when Admiral opponents are seated."""
    admiral_py = str(Path(__file__).resolve().parent.parent / "admiral" / "python")
    if admiral_py not in sys.path:
        sys.path.insert(0, admiral_py)
    from admiral_agent import AdmiralAgent
    from admiral_env import AdmiralEnv
    from admiral_rollout import load_admiral_model

    return AdmiralEnv, AdmiralAgent, load_admiral_model


def is_admiral_checkpoint(path):
    """Return True if `path` is an AdmiralNet checkpoint rather than a Commander checkpoint."""
    if not path:
        return False
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return isinstance(saved, dict) and str(saved.get("arch", "")).startswith("admiral")


def play(seed, seats=presets.SEATS, belief=None, checkpoint=None, max_ticks=3000, agents=None,
         opponents=None, record=None, ai_configs=None, admiral_opponents=None):
    """Play a game with the commander being trained in `agents` (or
    `seats` random seats), sampling its decisions, and record them.
    `opponents` maps other seats to frozen commander checkpoints, which
    play their most likely decisions under fog; `admiral_opponents` maps
    other seats to frozen AdmiralNet checkpoints (played via AdmiralEnv +
    TacticalExecutor); the built-in AI plays the rest, tuned per seat by
    `ai_configs` ({seat: AiConfig overrides}, see personas.py). With
    `record`, the game is also saved there for belief-model training."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    opponents = opponents or {}
    admiral_opponents = admiral_opponents or {}
    if agents is None:
        agents = sorted(int(s) for s in rng.choice(presets.PLAYERS, seats, replace=False))
    commander_seats = sorted(list(agents) + list(opponents))
    admiral_seats = sorted(list(admiral_opponents))
    all_played = sorted(commander_seats + admiral_seats)

    if admiral_seats:
        AdmiralEnv, AdmiralAgent, load_admiral_model = _load_admiral_runtime()
        env_ctx = AdmiralEnv()
    else:
        env_ctx = SolarisEnv()

    record_info = {
        "generator": "commander",
        "seed": int(seed),
        "commanderSeats": commander_seats,
        "admiralSeats": admiral_seats,
        "learnerSeats": list(agents),
        "checkpoint": str(checkpoint) if checkpoint else "untrained",
    }

    with env_ctx as env:
        if admiral_seats:
            result = env.reset(admiral_seats=admiral_seats,
                               commander_seats=commander_seats,
                               settings=presets.NAME, seed=seed,
                               max_ticks=max_ticks, fog=True, record=record,
                               record_info=record_info,
                               ai_configs=presets.builtin_configs(all_played, ai_configs),
                               cycle_only=cm.HOLD_ORDERS)
        else:
            result = env.reset(agents=commander_seats, settings=presets.NAME, seed=seed,
                               max_ticks=max_ticks, fog=True, record=record,
                               record_info=record_info,
                               ai_configs=presets.builtin_configs(all_played, ai_configs),
                               cycle_only=cm.HOLD_ORDERS)
        static = bd.Static(env.header())
        model = build_model(len(static.techs), belief, checkpoint)
        agent = cm.CommanderAgent(model, static, sample=True)
        frozen = {path: cm.CommanderAgent(build_model(len(static.techs), None, path), static)
                  for path in set(opponents.values())}
        admirals = (
            {path: AdmiralAgent(load_admiral_model(len(static.techs), path), static, sample=False)
             for path in set(admiral_opponents.values())}
            if admiral_seats else {}
        )
        torch.manual_seed(seed)

        steps = []
        last_cycle = {}
        while not result["done"]:
            for seat in result["seats"]:
                if seat in admiral_opponents:
                    adm = admirals[admiral_opponents[seat]]
                    obs = env.observe_admiral(seat)
                    decision, _ = adm.decide(obs, seat, record_step=False)
                    env.act_admiral(seat, decision)
                    continue
                if seat in opponents:
                    member = frozen[opponents[seat]]
                    obs = observe(env, member, seat)
                    env.act(seat, member.decide(obs, seat)[0])
                    continue

                obs = observe(env, agent, seat, truth_frame=True)
                decision, rec = agent.decide(obs, seat)
                env.act(seat, decision)
                if rec is None:  # held order weights: nothing to learn from
                    continue

                truth = cm.batch_inputs(static, obs["truthFrame"], seat, obs["candidates"],
                                        obs["tick"], False, ticks_to_end=obs.get("ticksToEnd"))
                bonus = 0.0
                if obs["cycle"] != last_cycle.get(seat):
                    last_cycle[seat] = obs["cycle"]
                    own = sum(1 for o in obs["frame"]["owner"] if o == seat)
                    ships = [row[1] for row in obs["frame"]["stats"]]
                    bonus = (STAR_SHARE_BONUS * own / static.S
                             + SHIP_SHARE_BONUS * ships[seat] / max(sum(ships), 1))
                steps.append((seat, obs["tick"], rec, truth, bonus))
            result = env.step()

        standings = env.standings()

    place = placements(standings)
    return pack(steps, place, agents, seed, standings)


def pack(steps, place, agents, seed, standings):
    """Stack a game's decisions into arrays, padding candidate lists."""
    C = max(r["inputs"]["cand_mask"].shape[1] for _, _, r, _, _ in steps)

    def pad(x, value=0):
        x = x[0].numpy()
        if x.ndim and x.shape[0] < C and x.shape[0] != 0:
            x = np.concatenate([x, np.full((C - x.shape[0],) + x.shape[1:], value, x.dtype)])
        return x

    out = {k: [] for k in ("seat", "tick", "logp", "bonus")}
    inputs, truths = {}, {}
    for seat, tick, rec, truth, bonus in steps:
        out["seat"].append(seat)
        out["tick"].append(tick)
        out["logp"].append(float(rec["logp"][0]))
        out["bonus"].append(bonus)
        for k, v in rec["act"].items():
            out.setdefault("act_" + k, []).append(pad(v) if k == "order" else v[0].numpy())
        for k, v in rec.get("logp_parts", {}).items():
            out.setdefault("logp_" + k, []).append(pad(v) if k == "order" else v[0].numpy())
        for k, v in rec["inputs"].items():
            inputs.setdefault(k, []).append(pad(v, -1 if k == "cand_star" else 0) if k.startswith("cand_") else v[0].numpy())
        for k in ("star_x", "player_x", "owner", "time", "ticks_to_end"):
            if k in truth:
                truths.setdefault(k, []).append(truth[k][0].numpy())

    arrays = {k: np.asarray(v) for k, v in out.items()}
    arrays.update({"in_" + k: np.stack(v) for k, v in inputs.items()})
    arrays.update({"truth_" + k: np.stack(v) for k, v in truths.items()})
    players = len(standings["players"])
    arrays["agents"] = np.array(agents)
    arrays["place"] = np.array([place[s] for s in agents])
    arrays["final_reward"] = np.array([placement_reward(place[s], players) for s in agents],
                                      np.float32)
    arrays["hired"] = np.array([standings["players"][s].get("hired", 0) for s in agents])
    arrays["hires_refused"] = np.array([standings["players"][s].get("hiresRefused", 0)
                                        for s in agents])
    arrays["place_all"] = np.array([place[p["seat"]] for p in standings["players"]])
    arrays["seed"] = np.array(seed)
    arrays["ticks"] = np.array(standings["tick"])
    return arrays


def eval_seats(seed, seats=presets.SEATS):
    """The seats an evaluation game on this seed gives the commander."""
    rng = np.random.default_rng(seed)
    return sorted(int(s) for s in rng.choice(presets.PLAYERS, seats, replace=False))


def play_eval(seed, seats=presets.SEATS, checkpoint=None, max_ticks=3000, sample=False,
              personas=None, opponent=None, record=None):
    """Play a seed's evaluation seats with the commander's most likely
    decisions (or as `sample` says, see CommanderAgent), under fog, and
    return their placements. Without a checkpoint, the built-in AI plays
    every seat with the whole game in view: the bar to beat.

    personas (a personas.py pool) gives every other built-in seat a flawed
    persona, the same ones for every checkpoint on a seed. opponent (a
    checkpoint) plays `seats` more seats, picked by the seed, with its most
    likely decisions; their placements come back under negative keys
    (-1 - seat), for head-to-head scoring."""
    import personas as pa
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agents = eval_seats(seed, seats)
    rng = np.random.default_rng(seed + 7_919)
    others = [s for s in rng.permutation(presets.PLAYERS).tolist() if s not in agents]
    rivals = sorted(others[:seats]) if opponent else []
    ai_configs, names = {}, {}
    if personas:
        for s, (name, config) in pa.assign(rng, [s for s in others if s not in rivals],
                                           personas).items():
            ai_configs[s], names[s] = config, name
    rival_is_admiral = bool(opponent and is_admiral_checkpoint(opponent))
    commander_seats = sorted(agents + ([] if rival_is_admiral else rivals)) if checkpoint else []
    admiral_seats = sorted(rivals) if (checkpoint and rival_is_admiral) else []
    all_played = sorted(commander_seats + admiral_seats)

    if admiral_seats:
        AdmiralEnv, AdmiralAgent, load_admiral_model = _load_admiral_runtime()
        env_ctx = AdmiralEnv()
    else:
        env_ctx = SolarisEnv()

    record_info = {
        "generator": "commander_eval",
        "seed": int(seed),
        "commanderSeats": commander_seats,
        "admiralSeats": admiral_seats,
        "agentSeats": list(agents) if checkpoint else [],
        "rivalSeats": list(rivals),
        "checkpoint": str(checkpoint) if checkpoint else "builtin",
        "opponent": str(opponent) if opponent else None,
    }

    with env_ctx as env:
        if admiral_seats:
            result = env.reset(admiral_seats=admiral_seats,
                               commander_seats=commander_seats,
                               settings=presets.NAME, seed=seed,
                               max_ticks=max_ticks, fog=True,
                               record=str(record) if record else None,
                               record_info=record_info,
                               ai_configs=presets.builtin_configs(all_played, ai_configs),
                               cycle_only=cm.HOLD_ORDERS)
        else:
            result = env.reset(agents=commander_seats, settings=presets.NAME, seed=seed,
                               max_ticks=max_ticks, fog=True,
                               record=str(record) if record else None,
                               record_info=record_info,
                               ai_configs=presets.builtin_configs(all_played, ai_configs),
                               cycle_only=cm.HOLD_ORDERS)
        if checkpoint:
            static = bd.Static(env.header())
            agent = cm.CommanderAgent(build_model(len(static.techs), None, checkpoint), static,
                                      sample=sample)
            if rival_is_admiral:
                rival = AdmiralAgent(load_admiral_model(len(static.techs), opponent), static,
                                     sample=False)
            elif opponent:
                rival = cm.CommanderAgent(build_model(len(static.techs), None, opponent), static)
            else:
                rival = None
        while not result["done"]:
            for seat in result["seats"]:
                if rival_is_admiral and seat in rivals:
                    obs = env.observe_admiral(seat)
                    env.act_admiral(seat, rival.decide(obs, seat, record_step=False)[0])
                    continue
                who = rival if seat in rivals else agent
                obs = observe(env, who, seat)
                env.act(seat, who.decide(obs, seat)[0])
            result = env.step()
        place = placements(env.standings())
    out = {s: place[s] for s in agents}
    out.update({-1 - s: place[s] for s in rivals})
    return out


def _job(args):
    out_dir, seed, seats, belief, checkpoint, max_ticks = args
    path = Path(out_dir) / f"r{seed}.npz"
    if path.exists():
        return seed, None
    arrays = play(seed, seats, belief, checkpoint, max_ticks)
    np.savez_compressed(str(path) + ".tmp.npz", **arrays)
    os.replace(str(path) + ".tmp.npz", path)
    return seed, dict(zip(arrays["agents"].tolist(), arrays["place"].tolist()))


if __name__ == "__main__":
    out_dir = sys.argv[1]
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else max(1, os.cpu_count() - 1)
    seats = int(sys.argv[5]) if len(sys.argv) > 5 else presets.SEATS
    belief = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else None
    checkpoint = sys.argv[7] if len(sys.argv) > 7 else None
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(out_dir, s, seats, belief, checkpoint, 3000) for s in range(first, first + games)]
    with Pool(workers) as pool:
        for seed, places in pool.imap_unordered(_job, jobs):
            print(f"seed {seed}: " + ("already done" if places is None else
                  "placements " + ", ".join(f"seat {s} -> {p}" for s, p in places.items())),
                  flush=True)
