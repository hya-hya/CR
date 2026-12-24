"""对照底包、热更、运行时与启动回执，防止跨版本或误报成功。"""
from __future__ import annotations

from contextlib import closing, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT.parent))

from audit_candidate_resources import ENGINE, MANIFEST, collect_resources, read_fingerprint, resource_path
import build
import build_config
from engine_check import verify_engine_check
from engine_profiles import EngineProfile, V15, V16, require_battle_bridge
from fl_royale.__main__ import _verify_signed_apk, main
from fl_royale.models import local_catalog
from launch_check import parse_result
from package_runtime_update import DEFAULT_UPDATE, SCDB, package_update, sha256, update_source, verify_base, verify_resources
from pull_device_inputs import pull_all


class OfflineModelTest(unittest.TestCase):
    def test_verified_offline_opponents(self):
        from dataclasses import replace

        catalog = local_catalog()
        self.assertEqual([m.id for m in catalog.models], ["hog26_tactics", "firstlight_hog26_legacy"])
        self.assertEqual(catalog.default, "hog26_tactics")
        teacher = catalog.select("firstlight_hog26_legacy")
        self.assertIsNone(teacher.replay_checkpoint)
        teacher.verify()
        with self.assertRaisesRegex(ValueError, "权重摘要不匹配"):
            replace(teacher, sha256="0"*64).verify()
        model = catalog.select()
        self.assertEqual(model.deck, "hog26")
        model.verify()
        with self.assertRaisesRegex(ValueError, "回放模型权重摘要不匹配"):
            replace(model, replay_sha256="0"*64).verify()
        self.assertNotIn("replay_checkpoint", model.public())


class OfflineArenaTest(unittest.TestCase):
    def test_only_v16_local_player_uses_highest_arena(self):
        from stage_mobile_semantics import stage

        template = Path("native_runner/data/native_match.json")
        original = json.loads((ROOT.parent / template).read_text(encoding="utf-8"))
        for profile in (V15, V16):
            with self.subTest(version=profile.apk_version), tempfile.TemporaryDirectory() as tmp:
                stage(Path(tmp), profile)
                staged = json.loads((Path(tmp) / template).read_text(encoding="utf-8"))
                if profile == V16:
                    player = staged["battle"]["avatar0"]
                    self.assertEqual((player["arena"], player["scr"]), (54000144, 13500))
                    for field in ("arena", "scr"):
                        player[field] = original["battle"]["avatar0"][field]
                self.assertEqual(staged, original)


class ResourceAuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "base.apk"
        self.update = self.root / "resources"
        self.update.mkdir()

    def make_base(self, *, more=None, arch=183, version="16.635.1"):
        elf = bytearray(20)
        elf[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<H", elf, 18, arch)
        files = {"direct": b"apk", "db/entry": b"scdb", "pushnotifications/.gitkeep": b""}
        files.update(more or {})
        rows = [{"file": name, "sha": hashlib.sha1(data).hexdigest()} for name, data in files.items()]
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE asset(data BLOB)")
            db.execute("INSERT INTO asset VALUES (?)", (b"scdb",))
            db.commit()
            content = db.serialize()
        with zipfile.ZipFile(self.base, "w") as apk:
            apk.writestr("AndroidManifest.xml", b"manifest")
            apk.writestr(ENGINE, bytes(elf))
            apk.writestr(MANIFEST, json.dumps({"version": version, "files": rows}))
            apk.writestr(SCDB, content)
            apk.writestr("assets/direct", b"apk")

    def test_exact_placeholder_and_scdb(self):
        self.make_base()
        report, overlay = collect_resources(self.base, None, "16.635.1", collect_overlay=True)
        self.assertTrue(report["exact_manifest_coverage"])
        self.assertEqual(report["resources_verified"]["empty_placeholder"], 1)
        self.assertEqual(set(overlay), {"db/entry", "pushnotifications/.gitkeep", "fingerprint.json"})
        self.assertEqual(overlay["db/entry"], b"scdb")
        self.assertEqual(overlay["pushnotifications/.gitkeep"], b"")

    def test_only_known_empty_file_allowed(self):
        self.make_base(more={"pushnotifications/.gitkeep": b"a", "other/.gitkeep": b""})
        report, _ = collect_resources(self.base, None, "16.635.1")
        self.assertFalse(report["exact_manifest_coverage"])
        self.assertEqual(report["missing_count"], 2)
        self.make_base(version="15.535.86")
        report, _ = collect_resources(self.base, None, "15.535.86")
        self.assertEqual(report["missing_count"], 1)

    def test_changed_update_never_falls_back_to_good_apk(self):
        self.make_base()
        (self.update / "direct").write_bytes(b"different")
        report, _ = collect_resources(self.base, self.update, "16.635.1")
        self.assertFalse(report["exact_manifest_coverage"])
        self.assertEqual(report["mismatch_examples"], ["direct"])
        (self.update / "direct").write_bytes(b"apk")
        report, files = collect_resources(self.base, self.update, "16.635.1", collect_overlay=True)
        self.assertTrue(report["exact_manifest_coverage"])
        self.assertNotIn("direct", files)

    def test_path_traversal_links_and_duplicates_rejected(self):
        for name in ["a/../b", ".", "..", "/a", "a\\b", "a//b", "a:b", "a/b/", "fingerprint.json", "a\x00b"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                resource_path(name)
        row = {"file": "direct", "sha": "f" * 40}
        for rows in [[row, row], [{"file": "a", "sha": "wrong"}], [None], []]:
            with self.assertRaises(ValueError):
                read_fingerprint(json.dumps({"version": "16.635.1", "files": rows}).encode())
        self.make_base()
        sibling = self.root / "outside"
        sibling.write_bytes(b"apk")
        (self.update / "direct").symlink_to(sibling)
        with self.assertRaises(ValueError):
            collect_resources(self.base, self.update, "16.635.1")

    def test_reject_wrong_abi_and_unknown_engine(self):
        self.make_base(arch=62)
        with self.assertRaisesRegex(ValueError, "AArch64"):
            collect_resources(self.base, None, "16.635.1")
        self.make_base()
        with self.assertRaisesRegex(ValueError, "未知 ARM64"):
            verify_base(self.base)
        with self.assertRaises(ValueError):
            verify_engine_check(self.base, {ENGINE: V16.libg_sha256})
        with self.assertRaises(ValueError):
            collect_resources(self.base, None, "15.535.86")

    def test_bad_directory_or_wrong_fingerprint(self):
        (self.update / "fingerprint.json").write_text('{"version":"16.635.1"}')
        with self.assertRaisesRegex(ValueError, "指纹不匹配"):
            verify_resources(self.update, V16)
        cfg = {"runtime_update": DEFAULT_UPDATE, "explicit_update": True}
        self.assertEqual(update_source(cfg, V16), DEFAULT_UPDATE)
        self.assertIsNone(update_source({"runtime_update": None}, V16))
        with self.assertRaises(ValueError):
            update_source({"runtime_update": None}, V15)
        with self.assertRaises(FileNotFoundError), patch("pull_device_inputs.resolve_adb", side_effect=AssertionError):
            pull_all(skip_apk=True, apk_out=self.root / "missing.apk", update_out=self.root / "absent")

    def test_existing_files_retained(self):
        sentinel = self.update / "existing"
        sentinel.write_bytes(b"keep")
        with self.assertRaises(FileExistsError), patch("pull_device_inputs.resolve_adb", side_effect=AssertionError):
            pull_all(skip_apk=True, apk_out=self.base, update_out=self.update)
        self.assertEqual(sentinel.read_bytes(), b"keep")


class EngineSelectionTest(unittest.TestCase):
    def test_v15_rules_preserved_and_v16_separated(self):
        self.assertEqual(V15.ruleset_id, "aea83444543611abb082da5753db09d29c7c73c9bcb3e6588ce0a66b48066158")
        self.assertNotEqual(V15.ruleset_id, V16.ruleset_id)
        require_battle_bridge(V15)
        require_battle_bridge(V16)
        unknown = EngineProfile("17.0.0", "17.0.0", "0" * 64, "1" * 64, "2" * 40, "3" * 64, "4" * 64)
        with self.assertRaisesRegex(ValueError, "17.0.0"):
            require_battle_bridge(unknown)

    def test_stale_apk_and_receipt_do_not_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "result.apk"
            target.write_bytes(b"old")
            receipt = {"package": "com.firstlight.offline", "apk_sha256": sha256(target),
                       "engine_libg_sha256": V15.libg_sha256, "content_version": V15.content_version}
            proof = target.with_suffix(".build.json")
            proof.write_text(json.dumps(receipt))
            self.assertEqual(_verify_signed_apk(target), receipt)
            with patch.object(build, "verify_base", return_value={"libg_sha256": V16.libg_sha256}), \
                    patch("fl_royale.__main__._install_and_launch") as install, self.assertRaises(ValueError):
                main(["run", "--base-apk", str(Path(tmp) / "new.apk"), "--output", str(target)])
            install.assert_not_called()
            self.assertEqual(target.read_bytes(), b"old")
            for change in ({"content_version": V16.content_version}, {"package": "com.firstlight.enginecheck"},
                           {"apk_sha256": "0" * 64}, {"engine_build_id": V16.build_id}):
                proof.write_text(json.dumps(dict(receipt, **change)))
                with self.assertRaises(ValueError):
                    _verify_signed_apk(target)

    def test_log_requires_current_run_real_backend_and_full_parity(self):
        token = "1" * 32
        digest = "c" * 64
        log = (f"runtime_begin id={token}\nengine_loaded abi=aarch64\npython_started\nort_backend=binder\n"
               f"model ready sha256={digest} load_ms=123\nparity_ok steps=6 actions=2 max_abs_diff=1.6E-6\n"
               f"runtime_ok id={token} ruleset={V16.ruleset_id} model=test first=installed second=reused abi=aarch64")
        opts = dict(model="test", model_sha=digest, arch="aarch64", with_engine=True, split=True)
        self.assertIsNone(parse_result(log, "2" * 32, **opts))
        result = parse_result(log, token, **opts)
        self.assertTrue(result["runtime_libg_loaded"])
        self.assertFalse(result["gameplay_verified"])
        for key in ["steps=6", "engine_loaded", V16.ruleset_id, digest, "ort_backend=binder", "second=reused"]:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                parse_result(log.replace(key, "invalid"), token, **opts)
        with self.assertRaises(RuntimeError):
            parse_result(f"runtime_begin id={token}\nruntime_failed id={token}", token, **opts)


class DeviceInputsIntegrationTest(unittest.TestCase):
    def test_v16_local_inputs_and_reproducible_resource_bundle(self):
        cfg = build_config.load()
        path = cfg["base_apk"]
        if not path.is_file() or sha256(path) != V16.pristine_sha256:
            self.skipTest("未提供已核验的 16.635.1 ARM64 底包")
        cfg.update(runtime_update=None, explicit_update=False)
        code, status = build.check_environment(cfg, local_catalog(), emit_json=False)
        self.assertEqual(code, 0)
        self.assertTrue(status["game_inputs_ready"])
        self.assertTrue(status["inputs_ready"])
        self.assertTrue(status["native_bridge"]["ok"])
        self.assertEqual(status["native_bridge"]["supported_version"], V16.apk_version)
        resources = status["game_inputs"]["runtime_update"]
        self.assertEqual(resources["resources_listed"], 18151)
        self.assertEqual(sum(resources["resources_verified"].values()), 18151)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            extracted = folder / "resources"
            with patch("pull_device_inputs.resolve_adb", side_effect=AssertionError):
                pull_all(skip_apk=True, apk_out=path, update_out=extracted)
            self.assertEqual(verify_resources(extracted, V16), V16.content_version)
            initial = package_update(config=cfg, out=folder / "direct")
            rebuilt = package_update(extracted, config=cfg, out=folder / "extracted")
            self.assertEqual(initial, rebuilt)
            self.assertEqual(initial["file_count"], 6688)
            self.assertEqual(initial["files_sha256"]["assets.scdb"], V16.scdb_sha256)
            with zipfile.ZipFile(folder / "direct/runtime_update.zip") as bundle:
                self.assertEqual(len(bundle.namelist()), len(initial["files_sha256"]))
                for name, expected in initial["files_sha256"].items():
                    self.assertEqual(hashlib.sha256(bundle.read(name)).hexdigest(), expected, name)
            (extracted / "assets.scdb").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify_resources(extracted, V16)


if __name__ == "__main__":
    unittest.main()
