"""原版离线 APK 端上语义栈、自训 ONNX 推理闭环与原始 15.535 底包补丁链集成测试。"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
STAGE = BUILD / "mobile-semantics"
ASSETS = BUILD / "android-assets/firstlight"
PROBE_SO = BUILD / "libcrprobe-local-app.so"
RUNTIME_APK = ROOT / "android_runtime_smoke/localapp/build/outputs/apk/release/localapp-release-unsigned.apk"

sys.path.insert(0, str(ROOT / "tools"))
import build_config
from patch_base_bootstrap import patch_decoded_base


PRISTINE_MANIFEST = """<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="nullsroyale.rel.free">
    <uses-permission android:name="android.permission.INTERNET" />
    <application android:allowBackup="true" android:icon="@mipmap/ic_launcher" android:label="Null’s Royale">
        <activity android:name="com.supercell.clashroyale.GameApp" android:exported="true" android:screenOrientation="sensorPortrait">
            <intent-filter>
                <action android:name="android.intent.action.MAIN"/>
                <category android:name="android.intent.category.LAUNCHER"/>
            </intent-filter>
            <intent-filter>
                <action android:name="android.intent.action.VIEW"/>
                <data android:scheme="nullsroyale"/>
            </intent-filter>
        </activity>
        <provider android:name="androidx.core.content.FileProvider" android:authorities="nullsroyale.rel.free.provider" android:exported="false"/>
        <meta-data android:name="io.sentry.auto-init" android:value="false"/>
    </application>
</manifest>
"""

PRISTINE_APKTOOL_YML = """version: 2.12.1
apkFileName: nulls-royale.apk
sdkInfo:
  minSdkVersion: 21
  targetSdkVersion: 34
doNotCompress:
- resources.arsc
"""

PRISTINE_CLASH_GAMEAPP = """.class public Lcom/supercell/clashroyale/GameApp;
.super Lcom/supercell/titan/GameApp;

# virtual methods
.method public final a()Z
    .locals 3

    const/4 v0, 0x1

    return v0
.end method
"""

PRISTINE_TITAN_GAMEAPP = """.class public Lcom/supercell/titan/GameApp;
.super Landroid/app/Activity;

# direct methods
.method public constructor <init>()V
    .locals 0
    invoke-direct {p0}, Landroid/app/Activity;-><init>()V
    return-void
.end method

# virtual methods
.method public loadNative()V
    .locals 4

    const-string v3, "g"

    .line 120
    invoke-static {v3}, Ljava/lang/System;->loadLibrary(Ljava/lang/String;)V

    return-void
.end method

.method public onBackPressed()V
    .locals 1

    invoke-super {p0}, Landroid/app/Activity;->onBackPressed()V

    return-void
.end method
"""

PRISTINE_HTTP_SMALI = """.class public final Lp/m;
.super Ljava/lang/Object;

# instance fields
.field public final b:Lcom/supercell/titan/NativeHTTPConnection;

# virtual methods
.method public final run()V
    .locals 1
    .try_start_0
    nop
    .end_try_start_0
    .catch Ljava/io/IOException; {:try_start_0 .. :try_end_0} :catch_0
    :catch_0
    return-void
.end method
"""


def _build_rich_json_payload(ordinary: dict) -> dict:
    rich_objects = []
    for raw in ordinary["objects"]:
        slot = int(raw["slot"])
        oid = int(raw["nativeObjectId"])
        rich_objects.append({
            "slot": slot,
            "nativeObjectId": oid,
            "entityKey": [raw["owner"], -2, oid],
            "owner": raw["owner"],
            "cardId": raw["cardId"],
            "dataGlobalId": 34_000_000 + slot,
            "x": raw["x"],
            "y": raw["y"],
            "targetX": raw["targetX"],
            "targetY": raw["targetY"],
            "objectIndex": raw["objectIndex"],
            "secondaryIndex": raw["secondaryIndex"],
            "hp": raw["hp"],
            "maxHp": raw["maxHp"],
            "shield": None,
            "targetEntityKey": None,
            "targetEntityValidated": False,
            "attackSequenceStage": None,
            "activeEffects": [],
            "invisibleCount": 0,
            "visibilityState": "visible",
            "projectile": None,
            "entityResourceRuntime": None,
            "periodicAttackModifierRuntime": None,
            "captureRuntime": None,
            "thresholdRelocationRuntime": None,
            "components": {"valid": False, "count": 0, "capacity": 0, "slots": []},
        })
    authoritative_fields = (
        "nativeObjectId", "dataGlobalId", "targetEntityKey", "shield.current", "shield.max",
        "attackSequenceStage", "activeEffects", "activeEffects.buffGlobalId", "activeEffects.name",
        "activeEffects.remainingMs", "activeEffects.sourceEntityKey", "invisibleCount",
        "projectile.dragStage", "entityResourceRuntime", "periodicAttackModifierRuntime",
        "captureRuntime", "thresholdRelocationRuntime",
    )
    derived_fields = (
        "entityKey", "activeEffects.sourceEntityValidated", "visibilityState",
        "projectile", "projectile.projectileDataGlobalId", "projectile.sourceEntityKey",
        "projectile.targetEntityKey", "projectile.homingTargetEntityKey", "projectile.destination",
        "projectile.terminal", "projectile.nativePhase", "players.ownerRoot", "players.abilityRuntime",
        "players.abilityRuntime.buttonState", "players.abilityRuntime.cooldown",
        "players.abilityRuntime.charges", "players.evolutionRuntime", "players.evolutionRuntime.cycle",
    )
    return {
        "ok": True,
        "schema": "native-rich-telemetry.v3",
        "tick": ordinary["tick"],
        "generation": ordinary["generation"],
        "stateEpoch": ordinary["stateEpoch"],
        "count": len(rich_objects),
        "returned": len(rich_objects),
        "truncated": False,
        "objects": rich_objects,
        "provenance": {
            **{name: {"status": "authoritative"} for name in authoritative_fields},
            **{name: {"status": "derived"} for name in derived_fields},
            "players.evolutionRuntime.playedForm": {"status": "unavailable"},
        },
        "capabilities": {
            **{name: {"status": "authoritative"} for name in (
                "targetEntity", "shield", "attackSequenceStage", "buffs", "invisibility"
            )},
            "projectile": {"status": "derived"},
            "abilityRuntime": {"status": "derived"},
            "evolutionRuntime": {"status": "derived"},
            "impact": {"status": "unavailable"},
        },
        "players": [
            {
                "owner": owner,
                "ownerRootValidated": False,
                "ownerEntityKey": None,
                "abilityRuntime": None,
                "evolutionRuntime": None,
            }
            for owner in (0, 1)
        ],
        "combatEvents": {
            "ok": True,
            "schema": "native-combat-events.v1",
            "generation": ordinary["generation"],
            "stateEpoch": ordinary["stateEpoch"],
            "observationTick": ordinary["tick"],
            "capacity": 1024,
            "hookSetAttested": True,
            "hookSetInstalled": True,
            "capability": {
                "status": "derived",
                "source": "exact-build-native-hook-ring",
                "validation": "test-exact-build-guards",
                "confidence": "high",
                "failClosed": True,
            },
            "epochFirstSequence": 1,
            "oldestRetainedSequence": 1,
            "nextSequence": 1,
            "overflowCount": 0,
            "sequenceGapBeforeOldest": False,
            "rejectedCaptureCount": 0,
            "complete": True,
            "events": [],
        },
    }


def _native_capture_fixture(match_dict: dict, tick: int) -> dict:
    """构造与 libcrprobe build_normal_tick_atomic_json_locked 同构的原版双层捕获快照。"""
    from native_runner.card_specs import build_card_catalog

    costs = {spec.card_id: int(spec.elixir_cost or 0) for spec in build_card_catalog().specs}
    costs[26000107] = 4
    level = match_dict["battle"]["lvlcap"]
    players = []
    for owner in (0, 1):
        cards = [int(row["d"]) for row in match_dict["battle"][f"deck{owner}"]["sp"]]
        deck_rows = [{"cardId": cid, "deckSlot": slot, "level": level} for slot, cid in enumerate(cards)]
        hand_rows = []
        for slot in range(4):
            cid = cards[slot]
            cost = costs[cid]
            hand_rows.append({
                "handIndex": slot,
                "cardId": cid,
                "commandCardId": cid,
                "deckSlot": slot,
                "cost": cost,
                "cardParameter": (cost << 28) | ((slot + 1) << 22),
            })
        cycle_rows = [{"cardId": cards[4 + i], "deckSlot": 4 + i, "cycleIndex": i} for i in range(4)]
        players.append({
            "owner": owner,
            "elixirRaw": 70000,
            "elixir": 7.0,
            "deck": deck_rows,
            "hand": hand_rows,
            "cycle": cycle_rows,
            "nextCard": {"deckSlot": 4, "cardId": cards[4]},
        })
    towers = (
        (0, "king", 9000, 3000, 4824),
        (0, "left", 3500, 6500, 3052),
        (0, "right", 14500, 6500, 3052),
        (1, "king", 9000, 29000, 4824),
        (1, "left", 3500, 25500, 3052),
        (1, "right", 14500, 25500, 3052),
    )
    if level == 16:
        towers = [(owner, kind, x, y, 7728 if kind == "king" else 4858)
                  for owner, kind, x, y, _ in towers]
    objects = [
        {
            "slot": idx,
            "nativeObjectId": 5_000_000 + idx,
            "objectIndex": 100 + idx,
            "secondaryIndex": 0,
            "owner": owner,
            "cardId": 27000000 + idx,
            "kind": kind,
            "x": x,
            "y": y,
            "targetX": x,
            "targetY": y,
            "hp": hp,
            "maxHp": hp,
        }
        for idx, (owner, kind, x, y, hp) in enumerate(towers)
    ]
    ordinary = {
        "ok": True,
        "source": "fl_royale.stock_test",
        "tick": tick,
        "generation": 1,
        "stateEpoch": 1,
        "tickStable": True,
        "rndSeed": match_dict["rndSeed"],
        "finalized": False,
        "winner": None,
        "crownsRaw": [0, 0],
        "count": len(objects),
        "returned": len(objects),
        "truncated": False,
        "objects": objects,
        "players": players,
    }
    rich = _build_rich_json_payload(ordinary)
    return {"schema": "native-normal-tick-capture.v1", "tick": tick, "ordinary": ordinary, "rich": rich}


class StockOfflinePipelineTest(unittest.TestCase):
    def test_probe_and_runtime_carrier_pure_arm64(self):
        self.assertTrue(PROBE_SO.is_file(), f"缺少编译产物 {PROBE_SO}")
        with PROBE_SO.open("rb") as f:
            header = f.read(20)
        self.assertEqual(header[:4], b"\x7fELF")
        self.assertEqual(header[4], 2, "libcrprobe 必须是 64 位 ELF")
        (e_machine,) = struct.unpack_from("<H", header, 18)
        self.assertEqual(e_machine, 183, "libcrprobe 必须是 EM_AARCH64 (183)")

        self.assertTrue(RUNTIME_APK.is_file(), f"缺少端上运行时载体 {RUNTIME_APK}")
        with zipfile.ZipFile(RUNTIME_APK) as apk:
            names = apk.namelist()
            abis = {n.split("/")[1] for n in names if n.startswith("lib/") and len(n.split("/")) > 2}
            self.assertEqual(abis, {"arm64-v8a"})
            self.assertFalse(any("x86_64" in n for n in names if n.startswith("assets/chaquopy/")))
            self.assertFalse(any(n.endswith(("index.html", "app.js", "style.css")) for n in names))

    def test_mobile_fair_and_onnx_end_to_end_in_isolated_process(self):
        """在独立子进程中仅加载 build/mobile-semantics (firstlight_numpy 替代 torch)，端到端验证 FirstLight ONNX 推理与解码。"""
        catalog = json.loads((ASSETS / "ai_catalog.json").read_text(encoding="utf-8"))
        model_id = catalog["default"]
        model_dir = ASSETS / "models" / model_id
        if model_id == "hog26_tactics":
            self.assertEqual({p.name for p in model_dir.iterdir()}, {"replay.npz"})
            from fl_royale.models import digest
            row = next(m for m in catalog["models"] if m["id"] == model_id)
            self.assertEqual(row["replay_asset_sha256"], digest(model_dir / "replay.npz"))
            self.assertEqual(row["sha256"], row["replay_sha256"])
            if len(catalog["models"]) == 1:
                return
            model_id = "firstlight_hog26_legacy"
            model_dir = ASSETS / "models" / model_id
            self.assertIn(model_id, {m["id"] for m in catalog["models"]})
        script = f"""
import json, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

stage = Path({str(STAGE)!r})
model_dir = Path({str(model_dir)!r})
sys.path.insert(0, str(stage))

import mobile_fair
import native_runner
assert Path(native_runner.__file__).resolve().is_relative_to(stage)
assert mobile_fair.prewarm() == "ready"

deck = [26000000, 26000001, 26000005, 28000001, 28000000, 26000003, 26000014, 26000018]
match_json = mobile_fair.create_match(json.dumps(deck), {model_id!r}, "", "hog26")
print(match_json)
"""
        match_out = subprocess.check_output([sys.executable, "-c", script], text=True).strip()
        fixture_match = json.loads(match_out)
        cap85 = _native_capture_fixture(fixture_match, 85)
        cap90 = _native_capture_fixture(fixture_match, 90)
        cap95 = _native_capture_fixture(fixture_match, 95)

        with tempfile.TemporaryDirectory() as tmp:
            frames_file = Path(tmp) / "frames.json"
            frames_file.write_text(json.dumps({"match": fixture_match, "frames": [cap85, cap90, cap95]}), encoding="utf-8")
            infer_script = f"""
import json, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

stage = Path({str(STAGE)!r})
model_dir = Path({str(model_dir)!r})
payload = json.loads(Path({str(frames_file)!r}).read_text(encoding="utf-8"))
sys.path = [str(stage)] + [p for p in sys.path if "repo" not in p]

import mobile_fair
schema = json.loads((model_dir / "schema.json").read_text(encoding="utf-8"))
binding = json.loads((model_dir / "binding.json").read_text(encoding="utf-8"))
opts = ort.SessionOptions()
opts.log_severity_level = 3
sess = ort.InferenceSession(str(model_dir / "policy.onnx"), opts, providers=["CPUExecutionProvider"])

adapter = mobile_fair.MobileFair(payload["frames"][0], match=payload["match"])
state = [np.zeros(entry["shape"], np.float32) for entry in schema["inputs"][89:91]]
first = True
decoded_steps = []
for cap in payload["frames"][1:]:
    adapter.observe(cap)
    raw_inputs = adapter.ordered_inputs(schema)
    assert len(raw_inputs) == 89
    tensors = [np.frombuffer(blob, entry["dtype"]).reshape(entry["shape"])
               for blob, entry in zip(raw_inputs, schema["inputs"][:89], strict=True)]
    draws = np.full((1, 8), 0.35, dtype=np.float32)
    tensors += state + [np.array([first], np.uint8), draws]
    feeds = {{spec["onnx_name"]: val for spec, val in zip(binding["inputs"], tensors, strict=True)}}
    outputs = sess.run([s["onnx_name"] for s in binding["outputs"]], feeds)
    state = outputs[6:8]
    first = False
    decision = {{s["name"]: val[0].tolist() for s, val in zip(schema["outputs"][:6], outputs[:6], strict=True)}}
    decoded = adapter.decode(decision)
    assert decoded.owner == 1
    decoded_steps.append({{"tick": cap["tick"], "gate": int(decision["gate"]), "actions": len(decoded.actions)}})
adapter.close()
print(json.dumps(decoded_steps))
"""
            res_text = subprocess.check_output([sys.executable, "-c", infer_script], text=True).strip()
            steps = json.loads(res_text)
            self.assertEqual([s["tick"] for s in steps], [90, 95])

    def test_pristine_and_bootstrapped_patch_chain(self):
        config = build_config.load()
        work = Path(tempfile.mkdtemp(dir=BUILD, prefix="test-patch-"))
        try:
            decoded = work / "decoded"
            runtime_decoded = work / "runtime"
            (decoded / "smali/com/supercell/clashroyale").mkdir(parents=True)
            (decoded / "smali/com/supercell/titan").mkdir(parents=True)
            (decoded / "smali/p").mkdir(parents=True)
            (decoded / "lib/arm64-v8a").mkdir(parents=True)
            (decoded / "AndroidManifest.xml").write_text(PRISTINE_MANIFEST, encoding="utf-8")
            (decoded / "apktool.yml").write_text(PRISTINE_APKTOOL_YML, encoding="utf-8")
            (decoded / "smali/com/supercell/clashroyale/GameApp.smali").write_text(PRISTINE_CLASH_GAMEAPP, encoding="utf-8")
            (decoded / "smali/com/supercell/titan/GameApp.smali").write_text(PRISTINE_TITAN_GAMEAPP, encoding="utf-8")
            (decoded / "smali/p/m.smali").write_text(PRISTINE_HTTP_SMALI, encoding="utf-8")
            shutil.copyfile(PROBE_SO, decoded / "lib/arm64-v8a/libcrprobe.so")

            # 1. 原始包引导 + 幂等重跑验证
            first = patch_decoded_base(decoded)
            self.assertEqual(first["mode"], "patched_pristine")
            second = patch_decoded_base(decoded)
            self.assertEqual(second["mode"], "already_bootstrapped")

            # 2. 解包真实编译出的端上运行时载体并跑完后续补丁链
            subprocess.run(
                [str(config["java"]), "-jar", str(config["apktool"]), "decode", str(RUNTIME_APK), "--no-res", "--output", str(runtime_decoded)],
                check=True,
                capture_output=True,
            )
            for script, extra, receipt_name in (
                ("tools/patch_ort_worker.py", ["--smoke-decoded", str(runtime_decoded)], "ort.json"),
                ("tools/patch_local_runtime.py", ["--runtime-decoded", str(runtime_decoded)], "runtime.json"),
                ("tools/patch_app_identity.py", [], "identity.json"),
            ):
                subprocess.run(
                    [sys.executable, "-B", str(ROOT / script), "--decoded", str(decoded), *extra, "--receipt", str(work / receipt_name)],
                    check=True,
                    capture_output=True,
                )

            final_manifest = (decoded / "AndroidManifest.xml").read_text(encoding="utf-8")
            self.assertIn('package="com.firstlight.offline"', final_manifest)
            self.assertNotIn("android.permission.INTERNET", final_manifest)
            self.assertNotIn("nullsroyale.rel.free", final_manifest)
            models = json.loads((ASSETS / "ai_catalog.json").read_text())["models"]
            needs_ort = any(row["id"] != "hog26_tactics" for row in models)
            game = (decoded / "smali/com/supercell/clashroyale/GameApp.smali").read_text()
            self.assertIn("LocalBattleRuntime;->start", game)
            self.assertEqual("GameOrtBootstrap;->start" in game, needs_ort)
            self.assertEqual("com.firstlight.ortservice.INFER" in final_manifest, needs_ort)
            self.assertTrue((decoded / "lib/arm64-v8a/libonnxruntime.so").is_file())
            self.assertTrue((decoded / "lib/arm64-v8a/libpython3.12.so").is_file())
            self.assertFalse((decoded / "lib/x86_64").exists())
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
