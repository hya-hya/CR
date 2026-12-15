"""支持从原始未修改的 15.535.13 ARM64 APK 直接注入离线引擎与探针引导，兼容已引导底包。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
PACKAGE = "nullsroyale.rel.free"

ENGINE_CLUSTER_APP_SMALI = """.class public Lcom/supercell/clashroyale/EngineClusterApplication;
.super Landroid/app/Application;


# direct methods
.method public constructor <init>()V
    .locals 0

    invoke-direct {p0}, Landroid/app/Application;-><init>()V

    return-void
.end method


# virtual methods
.method protected attachBaseContext(Landroid/content/Context;)V
    .locals 4

    invoke-super {p0, p1}, Landroid/app/Application;->attachBaseContext(Landroid/content/Context;)V

    sget v0, Landroid/os/Build$VERSION;->SDK_INT:I

    const/16 v1, 0x1c

    if-lt v0, v1, :done

    invoke-static {}, Landroid/app/Application;->getProcessName()Ljava/lang/String;

    move-result-object v0

    const-string v1, ":engine"

    invoke-virtual {v0, v1}, Ljava/lang/String;->lastIndexOf(Ljava/lang/String;)I

    move-result v2

    if-ltz v2, :done

    add-int/lit8 v2, v2, 0x1

    invoke-virtual {v0, v2}, Ljava/lang/String;->substring(I)Ljava/lang/String;

    move-result-object v3

    const-string v0, "engine0"

    invoke-virtual {v3, v0}, Ljava/lang/String;->equals(Ljava/lang/Object;)Z

    move-result v0

    if-nez v0, :done

    invoke-static {v3}, Landroid/webkit/WebView;->setDataDirectorySuffix(Ljava/lang/String;)V

    :done
    return-void
.end method
"""

ENGINE0_APP_SMALI = """.class public Lcom/supercell/clashroyale/Engine0App;
.super Lcom/supercell/clashroyale/GameApp;


# direct methods
.method public constructor <init>()V
    .locals 0

    invoke-direct {p0}, Lcom/supercell/clashroyale/GameApp;-><init>()V

    return-void
.end method
"""


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def patch_decoded_base(decoded: Path) -> dict[str, object]:
    decoded = decoded.resolve()
    if not decoded.is_relative_to(BUILD.resolve()) or decoded == BUILD.resolve():
        raise ValueError(f"Decoded APK tree must stay inside {BUILD}: {decoded}")

    game_smali = decoded / "smali/com/supercell/clashroyale/GameApp.smali"
    titan_smali = decoded / "smali/com/supercell/titan/GameApp.smali"
    manifest_path = decoded / "AndroidManifest.xml"
    for required in (game_smali, titan_smali, manifest_path):
        if not required.is_file():
            raise FileNotFoundError(f"底包解包目录缺少关键文件 {required}")

    game_text = game_smali.read_text(encoding="utf-8")
    manifest_text = manifest_path.read_text(encoding="utf-8")
    if '"crprobe"' in game_text:
        if 'android:name="com.supercell.clashroyale.EngineClusterApplication"' not in manifest_text:
            raise ValueError("底包已含 crprobe 引用，但缺少 EngineClusterApplication 声明")
        return {
            "schema": "firstlight.base-bootstrap.v1",
            "mode": "already_bootstrapped",
            "game_app_sha256": sha256_file(game_smali),
            "titan_game_app_sha256": sha256_file(titan_smali),
            "manifest_sha256": sha256_file(manifest_path),
        }

    # 1. Patch com.supercell.clashroyale.GameApp.a()Z (baksmali 空行风格与下游 patch_ort_worker 锚点严格一致)
    anchor = ".method public final a()Z\n    .locals 3\n"
    if game_text.count(anchor) != 1:
        raise ValueError("不支持的 GameApp.a() 布局，请确认输入为 15.535.13 原包")
    bootstrap = (
        "\n"
        '    const-string v0, "crprobe"\n'
        "\n"
        "    invoke-static {v0}, Ljava/lang/System;->loadLibrary(Ljava/lang/String;)V\n"
        "\n"
        "    const/4 v0, 0x0\n"
        "\n"
        "    return v0\n"
    )
    game_smali.write_text(game_text.replace(anchor, anchor + bootstrap, 1), encoding="utf-8", newline="\n")

    # 2. Patch com.supercell.titan.GameApp native 库加载序列与 nativeBootstrapProbe()
    titan_text = titan_smali.read_text(encoding="utf-8")
    pattern = (
        r'(    const-string v3, "g"\s+(?:\.line \d+\s+)*'
        r'invoke-static \{v3\}, Ljava/lang/System;->loadLibrary\(Ljava/lang/String;\)V)'
    )
    titan_updated, count = re.subn(
        pattern,
        lambda m: (
            '    const-string v3, "scid_sdk"\n\n'
            "    invoke-static {v3}, Ljava/lang/System;->loadLibrary(Ljava/lang/String;)V\n\n"
            + m[0]
            + '\n\n    const-string v3, "crprobe"\n\n'
            "    invoke-static {v3}, Ljava/lang/System;->loadLibrary(Ljava/lang/String;)V\n\n"
            "    invoke-static {}, Lcom/supercell/titan/GameApp;->nativeBootstrapProbe()V"
        ),
        titan_text,
    )
    if count != 1 or titan_updated.count("# direct methods") != 1:
        raise ValueError("不支持的 Titan GameApp 原生库加载布局")
    titan_updated = titan_updated.replace(
        "# direct methods",
        "# direct methods\n.method private static native nativeBootstrapProbe()V\n.end method\n",
        1,
    )
    titan_smali.write_text(titan_updated, encoding="utf-8", newline="\n")

    # 3. 注入 EngineClusterApplication 与 Engine0App 并更新 AndroidManifest.xml
    app_anchor = '<application android:allowBackup="true"'
    meta_anchor = '        <meta-data android:name="io.sentry.auto-init"'
    if app_anchor not in manifest_text or meta_anchor not in manifest_text:
        raise ValueError("AndroidManifest.xml 缺少预期的 application 或 sentry 锚点")
    manifest_updated = manifest_text.replace(
        app_anchor,
        '<application android:name="com.supercell.clashroyale.EngineClusterApplication" android:allowBackup="true"',
        1,
    )
    engine_activity = (
        '        <activity android:configChanges="keyboard|keyboardHidden|navigation|orientation|'
        'screenLayout|screenSize|smallestScreenSize" android:excludeFromRecents="true" '
        'android:exported="true" android:launchMode="singleTask" '
        'android:name="com.supercell.clashroyale.Engine0App" android:process=":engine0" '
        f'android:screenOrientation="sensorPortrait" android:taskAffinity="{PACKAGE}.engine0" '
        'android:theme="@android:style/Theme.NoTitleBar.Fullscreen" '
        'android:windowSoftInputMode="adjustNothing|stateUnchanged"/>\n'
    )
    manifest_updated = manifest_updated.replace(meta_anchor, engine_activity + meta_anchor, 1)
    manifest_path.write_text(manifest_updated, encoding="utf-8", newline="\n")

    clash_smali_dir = decoded / "smali/com/supercell/clashroyale"
    (clash_smali_dir / "EngineClusterApplication.smali").write_text(
        ENGINE_CLUSTER_APP_SMALI, encoding="utf-8", newline="\n"
    )
    (clash_smali_dir / "Engine0App.smali").write_text(
        ENGINE0_APP_SMALI, encoding="utf-8", newline="\n"
    )

    return {
        "schema": "firstlight.base-bootstrap.v1",
        "mode": "patched_pristine",
        "game_app_sha256": sha256_file(game_smali),
        "titan_game_app_sha256": sha256_file(titan_smali),
        "manifest_sha256": sha256_file(manifest_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = patch_decoded_base(args.decoded)
    receipt_path = args.receipt.resolve()
    if not receipt_path.is_relative_to(BUILD.resolve()):
        raise ValueError(f"Receipt must stay inside {BUILD}: {receipt_path}")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"底包引导状态：{receipt['mode']}")


if __name__ == "__main__":
    main()
