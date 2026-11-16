"""Record policy-vs-policy duels as collected-replay payloads for IL cache builds.

Runs one native engine match through ``BattleEnvV1`` exactly like
``offline_duel.run_ai_duel``, then writes a ``record.json`` holding every
PLAY_CARD micro action (tick, card, absolute native grid + subcell) plus
terminal crowns/tower HP needed to synthesize a royaleapi-battle-replay.v1
payload via ``tools/duel_to_replay.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import asdict, fields
import json
from pathlib import Path

import torch

from native_runner.battle_env import (
    BattleEnvV1,
    ENTITY_LIMIT,
    EVENT_LIMIT,
    EVENT_WINDOW_TICKS,
    STANDARD_MATCH_TICKS,
)
from native_runner.card_specs import sha256_file
from native_runner.contracts import ActionKind, ActionV1, EnvironmentConfigV1
from native_runner.cr_native_env import FIRST_PLAYABLE_TICK
from native_runner.cr_native_env import DEFAULT_HOST, DEFAULT_PORT, NATIVE_RENDER_SPEEDS, NativeClashEnv, RunnerError
from native_runner.match_factory import MatchConfig
from native_runner.rich_telemetry_adapter import RuntimeEffectCatalog
from native_runner.ruleset import RulesetManifestV1, build_ruleset_manifest
from native_runner.training.v4.expert import FIRST_POLICY_DECISION_TICK, POLICY_DECISION_TICKS
from native_runner.training.v4.factory import production_semantic_bundle
from native_runner.training.v4.offline_agent import _rendered_action
from native_runner.training.v4.policy_session import build_policy_session_v4, load_policy_v4


def build_guest_ruleset_manifest(
    guest_content_dir: Path, environment_config: EnvironmentConfigV1
) -> RulesetManifestV1:
    """Rebind the stock ruleset manifest to the content actually on the guest.

    The checked-in competitive manifest pins the 15.535.86 runtime-update
    fixture from the original training host.  This AVD only ships the bundled
    15.535.3 content, so the file/config identities for fingerprint.json and
    assets.scdb are swapped for the guest bytes while every catalog and
    contract hash is preserved.
    """

    fingerprint = (guest_content_dir / "fingerprint.json").resolve()
    assets = (guest_content_dir / "assets.scdb").resolve()
    if not fingerprint.is_file() or not assets.is_file():
        raise FileNotFoundError(f"guest content missing under {guest_content_dir}")
    base = build_ruleset_manifest(environment_config=environment_config)
    files = {group: dict(values) for group, values in base.files.items()}
    files["data"] = {
        name: digest for name, digest in files["data"].items() if Path(name).name != "fingerprint.json"
    }
    files["data"][fingerprint.as_posix()] = sha256_file(fingerprint)
    files["visual"] = {
        name: digest
        for name, digest in files["visual"].items()
        if Path(name).name not in {"fingerprint.json", "assets.scdb"}
    }
    files["visual"][fingerprint.as_posix()] = files["data"][fingerprint.as_posix()]
    files["visual"][assets.as_posix()] = sha256_file(assets)
    config = dict(base.config)
    config["runtime_content_version"] = "15.535.3"
    config["runtime_content_manifest_sha1"] = "4a64dd8ad42e052d7dd51672fbaedc40155c5e7d"
    return dataclasses.replace(
        base,
        ruleset_version="15.535.3",
        files=files,
        config=config,
        ruleset_id="",
    )


def run_recorded_duel(
    checkpoints: tuple[str | Path, str | Path],
    match: MatchConfig,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    device: str = "cpu",
    speed: float = 4.0,
    guest_content: Path | None = None,
    artifact_dir: Path,
) -> dict:
    if speed not in NATIVE_RENDER_SPEEDS:
        raise ValueError("unsupported native render speed")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    first = load_policy_v4(checkpoints[0], device=device)
    second = (
        first
        if Path(checkpoints[0]).resolve() == Path(checkpoints[1]).resolve()
        else load_policy_v4(checkpoints[1], device=device)
    )
    loaded = (first, second)
    bundle = production_semantic_bundle()
    manifest = (
        build_guest_ruleset_manifest(
            guest_content,
            EnvironmentConfigV1(
                warmup_ticks=FIRST_PLAYABLE_TICK,
                max_battle_ticks=STANDARD_MATCH_TICKS,
                entity_limit=ENTITY_LIMIT,
                event_limit=EVENT_LIMIT,
                event_window_ticks=EVENT_WINDOW_TICKS,
                include_native_digest=True,
            ),
        )
        if guest_content is not None
        else None
    )
    native = NativeClashEnv(host, port, timeout=30.0)
    native.public_card_play_events_from_combat_ring = True
    environment = BattleEnvV1(
        native=native,
        card_catalog=bundle.native_card_catalog,
        semantic_subset_contract=bundle.semantic_subset_contract,
        effect_catalog=RuntimeEffectCatalog.from_catalog(bundle.native_effect_catalog),
        ruleset_manifest=manifest,
        ruleset_id="unmanifested-guest-15.535.3" if manifest is None else None,
    )
    sessions = []
    plays: list[dict] = []
    terminated = truncated = False
    final_observations = None
    try:
        observations, _info = environment.reset(
            match_config=match,
            options={
                # The guest's app frame loop never advances the native-render
                # scene (nativeTick stays 0 and advance-native wedges the probe
                # socket), so duels run on the deterministic headless path the
                # resident PPO lanes already use.
                "render_mode": "headless",
                "allow_initial_remaining_runtime_rejections": True,
                "decision_ticks": POLICY_DECISION_TICKS,
                "event_driven_decisions": False,
            },
        )
        initial_elixir = {
            owner: next(p.elixir_exact for p in observations[owner].players if p.owner == owner) for owner in (0, 1)
        }
        for owner in (0, 1):
            session = build_policy_session_v4(
                environment, loaded[owner].model, actor_owner=owner, device=device, sample=False
            )
            sessions.append(session)
            session.start_episode(observations[owner], initial_elixir=initial_elixir)
        # Headless matches advance via explicit step() calls inside env.step; no
        # renderer speed/resume applies on this path.
        _ = speed
        with (artifact_dir / "decisions.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            while not terminated and not truncated:
                commands = {owner: (ActionV1.wait(owner, ticks=POLICY_DECISION_TICKS),) for owner in (0, 1)}
                for owner in (0, 1):
                    observation = observations[owner]
                    if observation.tick < FIRST_POLICY_DECISION_TICK:
                        sessions[owner].tensorizer.tensorize(observation, validate=False)
                        continue
                    decision = sessions[owner].decide(observation)
                    selected = tuple(_rendered_action(action) for action in decision.decoded.actions)
                    commands[owner] = selected or commands[owner]
                    tick = int(observation.tick)
                    for action in selected:
                        if action.kind == ActionKind.PLAY_CARD:
                            plays.append(
                                {
                                    "tick": tick,
                                    "owner": owner,
                                    "card_id": int(action.card_id),
                                    "hand_slot": int(action.hand_slot),
                                    "target_grid": [int(v) for v in action.target_grid] if action.target_grid else None,
                                    "subcell_offset": [float(v) for v in action.subcell_offset]
                                    if action.subcell_offset
                                    else None,
                                    "execute_offset_ticks": int(action.execute_offset_ticks),
                                }
                            )
                    log.write(
                        json.dumps(
                            {"tick": tick, "owner": owner, "actions": [a.to_dict() for a in commands[owner]]}
                        )
                        + "\n"
                    )
                observations, _rewards, terms, truncs, _info = environment.step(commands, record_trace=False)
                terminated = bool(terms.get("__all__", all(terms.values())))
                truncated = bool(truncs.get("__all__", all(truncs.values())))
                final_observations = observations
        record = {
            "match": asdict(match),
            "checkpoints": [
                {"path": str(policy.checkpoint_path), "id": policy.checkpoint_id} for policy in loaded
            ],
            "terminal_tick": int(final_observations[0].tick) if final_observations else None,
            "terminated": terminated,
            "truncated": truncated,
            "plays": plays,
            "owners": {},
        }
        if final_observations is not None:
            for owner in (0, 1):
                obs = final_observations[owner]
                crowns = next((int(p.crowns) for p in obs.players if p.owner == owner), 0)
                tower_hp = sum(
                    int(t.hitpoints)
                    for t in obs.towers
                    if int(getattr(t, "owner", -1)) == owner
                )
                record["owners"][str(owner)] = {"crowns": crowns, "tower_hp_total": tower_hp}
        (artifact_dir / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return record
    finally:
        for session in sessions:
            session.end_episode()
        try:
            native.pause()
        except RunnerError:
            pass
        finally:
            native.close_transport()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-0", required=True)
    parser.add_argument("--checkpoint-1", required=True)
    parser.add_argument("--match-config", type=Path, required=True)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--guest-content",
        type=Path,
        default=Path("artifacts/guest-content"),
        help="dir holding the guest's fingerprint.json/assets.scdb for ruleset attestation",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.match_config.read_text(encoding="utf-8"))
    for key in ("deck0", "deck1", "deck0_form_availability", "deck1_form_availability"):
        if key in config:
            config[key] = tuple(config[key])
    record = run_recorded_duel(
        (args.checkpoint_0, args.checkpoint_1),
        MatchConfig(
            **{field.name: config[field.name] for field in fields(MatchConfig) if field.init and field.name in config}
        ),
        host=args.host,
        port=args.port,
        device=args.device,
        speed=args.speed,
        guest_content=args.guest_content,
        artifact_dir=args.artifact_dir,
    )
    print(json.dumps({"terminal_tick": record["terminal_tick"], "owners": record["owners"], "plays": len(record["plays"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
