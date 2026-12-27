"""Check the published IPA against the local artifact."""

import hashlib
import json
import sys
import time
import subprocess
from pathlib import Path
from publish import BASE, BUNDLE, inspect_ipa, require

data = Path(sys.argv[1]).read_bytes()
v, b, _, _ = inspect_ipa(data)
url = BASE + f"ipa/{BUNDLE}/VivoCamera-{v}-{b}.ipa"


def download(address):
    return subprocess.check_output(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            "30",
            "--proto",
            "=https",
            "--max-filesize",
            str(max(8 * 1024**2, len(data))),
            address,
        ]
    )


for attempt in range(6):
    try:
        doc = json.loads(download(BASE + "source.json"))
        (app,) = [a for a in doc["apps"] if a.get("bundleIdentifier") == BUNDLE]
        require(
            app["downloadURL"] == app["versions"][0]["downloadURL"] == url, "public URL"
        )
        require(
            app["size"] == len(data) and app["versions"][0]["buildVersion"] == b,
            "public version",
        )
        require(app["version"] == app["versions"][0]["version"] == v, "public version mismatch")
        icon = BASE + "icons/" + BUNDLE + ".png"
        require(app["iconURL"] == icon and download(icon).startswith(b"\x89PNG"), "public icon")
        require(download(url) == data, "public IPA mismatch")
        print("Verified", url, hashlib.sha256(data).hexdigest())
        break
    except Exception:
        if attempt == 5:
            raise
        time.sleep(8)
