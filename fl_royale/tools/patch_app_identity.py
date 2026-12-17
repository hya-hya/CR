"""旧底包使用独立安卓应用标识和系统内置图标。"""
import argparse
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OLD = "nullsroyale.rel.free"
PACKAGE = "com.firstlight.offline"
APP_LABEL = "FL Royale"
ANDROID = "{http://schemas.android.com/apk/res/android}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--ppo", action="store_true", help="使用独立的离线训练包名")
    args = parser.parse_args()
    package = "com.firstlight.ppo" if args.ppo else PACKAGE
    label = "FL PPO" if args.ppo else APP_LABEL
    decoded = args.decoded.resolve()
    decoded.relative_to((ROOT / "build").resolve())
    if not args.receipt:
        raise ValueError("Patch receipt required")
    args.receipt.resolve().relative_to((ROOT / "build").resolve())
    manifest = decoded / "AndroidManifest.xml"
    text = manifest.read_text(encoding="utf-8")
    tree = ET.fromstring(text)
    if tree.get("package") != OLD or tree.find("application").get(ANDROID + "label") != "Firstlight Offline AI":
        raise ValueError("Expected the patched local app before identity isolation")
    # Class names/JNI entry points stay unchanged. Android package, provider
    # authorities and task affinities must all move together for coexistence.
    text = text.replace(OLD, package)
    text, count = re.subn(r'(<application\b[^>]*\bandroid:label=)"[^"]*"',
                         lambda match: match.group(1) + '"' + label + '"', text)
    if count != 1:
        raise ValueError("Application label anchor changed")
    text, count = re.subn(r'(<application\b[^>]*\bandroid:icon=)"[^"]*"', r'\1"@android:drawable/ic_media_play"', text)
    if count != 1:
        raise ValueError("Application icon anchor changed")
    # The independent offline app must not compete for the original deep link.
    scheme = "firstlight-ppo" if args.ppo else "firstlight-offline"
    text = text.replace('android:scheme="nullsroyale"', f'android:scheme="{scheme}"')
    result = ET.fromstring(text)
    if (result.get("package") != package or OLD in text
            or result.find("application").get(ANDROID + "label") != label):
        raise ValueError("Original application identity remains in manifest")
    manifest.write_text(text, encoding="utf-8")
    receipt = {"schema": "firstlight-app-identity.v1", "package": package, "label": label,
               "original_package_preserved": OLD,
               "icon_resource": "@android:drawable/ic_media_play",
               "provider_authorities": [p.get(ANDROID + "authorities") for p in result.findall("application/provider")]}
    args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
