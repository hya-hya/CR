"""Convert ``record_expert_duel`` output into collected-replay payloads.

Each ``record.json`` becomes a ``royaleapi-battle-replay.v1`` payload (the same
schema ``prepare_collected_replay`` consumes) plus one parquet row in
``dataset_root/replays/*.parquet`` so ``cache_builder`` can stream it like any
other collected dataset.

Coordinate/orientation conventions (from ``royaleapi_replay``):

- ``data_i = 1`` → the collector's "team" was True Red (top) → native owner 0,
  "opponent" is True Blue (bottom) → native owner 1.  The collector mirrors X,
  so ``collector_x = 17 - native_x``, ``collector_y = native_y`` and the x
  subcell offset is negated; native observable tick is ``source_tick + 1``, and
  recorded decisions land one tick after their observation tick, hence
  ``source_tick = recorded_tick``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from native_runner.card_specs import build_card_catalog
from native_runner.royaleapi_replay import ARENA_GRID_HEIGHT, ARENA_GRID_WIDTH
from native_runner.timeline import TICKS_PER_SECOND

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_FORM_SUFFIX = re.compile(r"(?:-(?:ev|hero)\d*)+$", re.IGNORECASE)


def _slug(name: str) -> str:
    base = _FORM_SUFFIX.sub("", name.strip())
    base = _CAMEL.sub("-", base).replace(" ", "-")
    return re.sub(r"-{2,}", "-", base).lower()


def _deck_entries(card_ids: list[int], names: dict[int, str], level: int) -> list[dict[str, Any]]:
    return [
        {
            "card_key": _slug(names[card_id]),
            "name": names[card_id],
            "level": level,
        }
        for card_id in card_ids
    ]


def record_to_payload(record: dict[str, Any], *, replay_tag: str | None = None) -> dict[str, Any]:
    match = record["match"]
    plays = record["plays"]
    owners = record.get("owners", {})
    catalog = build_card_catalog()
    names = {int(spec.card_id): str(spec.name) for spec in catalog.specs}

    missing = {int(play["card_id"]) for play in plays} - set(names)
    if missing:
        raise ValueError(f"record references unknown card ids: {sorted(missing)}")

    level = int(match.get("minimum_card_level") or match.get("level_cap") or 11)
    crowns = {owner: int((owners.get(str(owner)) or {}).get("crowns", 0)) for owner in (0, 1)}
    if crowns[0] > crowns[1]:
        result = "victory"
    elif crowns[0] < crowns[1]:
        result = "defeat"
    else:
        result = "draw"

    tag = replay_tag or hashlib.sha256(
        json.dumps(
            (
                match.get("deck0"),
                match.get("deck1"),
                match.get("seed"),
                record.get("terminal_tick"),
                [(p["tick"], p["owner"], p["card_id"]) for p in plays],
            ),
            separators=(",", ":"),
        ).encode()
    ).hexdigest()[:32]

    deck0 = [int(v) for v in match["deck0"]]
    deck1 = [int(v) for v in match["deck1"]]

    events: list[dict[str, Any]] = []
    for index, play in enumerate(plays):
        grid = play.get("target_grid")
        offset = play.get("subcell_offset")
        if not grid:
            continue
        grid_x, grid_y = int(grid[0]), int(grid[1])
        if not (0 <= grid_x < ARENA_GRID_WIDTH and 0 <= grid_y < ARENA_GRID_HEIGHT):
            raise ValueError(f"play {index} grid {grid} outside arena")
        offset_x = float(offset[0]) if offset else 0.0
        offset_y = float(offset[1]) if offset else 0.0
        events.append(
            {
                "source_index": index,
                "replay_tick_20hz": int(play["tick"]),
                "side": "team" if int(play["owner"]) == 0 else "opponent",
                "kind": "play_card",
                "card_key": _slug(names[int(play["card_id"])]),
                "source_fields": {"data_i": 1, "hand_slot": int(play.get("hand_slot", -1))},
                "coordinates": {
                    "inside_18x32_arena": True,
                    "grid_cell_floor": {
                        "x": ARENA_GRID_WIDTH - 1 - grid_x,
                        "y": grid_y,
                    },
                    "subcell_offset_from_floor_center": {
                        "x": -offset_x,
                        "y": offset_y,
                    },
                },
            }
        )

    return {
        "schema_version": "royaleapi-battle-replay.v1",
        "source": {
            "replay_tag": tag,
            "anonymized": True,
            "recorded_by": "tools/record_expert_duel.py",
            "checkpoints": record.get("checkpoints"),
        },
        "battle": {
            "requested_player_tag": "EXPERT0",
            "result": result,
            "team": {
                "crowns": crowns[0],
                "tower_hp_total": int((owners.get("0") or {}).get("tower_hp_total", 0)),
                "players": [
                    {
                        "name": str(match.get("owner0_name") or "expert-0"),
                        "tag": "EXPERT0",
                        "deck": _deck_entries(deck0, names, level),
                        "tower_card": {"card_key": "tower-princess", "level": level},
                    }
                ],
            },
            "opponent": {
                "crowns": crowns[1],
                "tower_hp_total": int((owners.get("1") or {}).get("tower_hp_total", 0)),
                "players": [
                    {
                        "name": str(match.get("owner1_name") or "expert-1"),
                        "tag": "EXPERT1",
                        "deck": _deck_entries(deck1, names, level),
                        "tower_card": {"card_key": "tower-princess", "level": level},
                    }
                ],
            },
        },
        "events": events,
        "replay": {
            "duration": {
                "timeline_seconds": round(int(record.get("terminal_tick") or 0) / TICKS_PER_SECOND, 2)
            }
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+", help="record.json files from record_expert_duel")
    parser.add_argument("--dataset-root", type=Path, required=True, help="dataset root holding replays/")
    parser.add_argument("--parquet-name", default="expert-duels.parquet")
    args = parser.parse_args(argv)

    replay_dir = args.dataset_root / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    out_dir = args.dataset_root / "payloads"
    out_dir.mkdir(parents=True, exist_ok=True)
    for record_path in args.records:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        payload = record_to_payload(record)
        tag = payload["source"]["replay_tag"]
        (out_dir / f"{tag}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        rows.append(
            {
                "replay_tag": tag,
                "requested_player_tag": payload["battle"]["requested_player_tag"],
                "payload_json": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            }
        )
        print(f"{record_path} -> {tag} ({len(payload['events'])} events, result={payload['battle']['result']})")

    if rows:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pylist(rows)
        pq.write_table(table, replay_dir / args.parquet_name)
        print(f"wrote {len(rows)} rows -> {replay_dir / args.parquet_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
