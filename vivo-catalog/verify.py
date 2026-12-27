"""Check the published IPA against the local artifact."""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from publish import BASE, BUNDLE, inspect_ipa, require

data = Path(sys.argv[1]).read_bytes()
v, b, _, _ = inspect_ipa(data)
url = BASE + f"ipa/{BUNDLE}/VivoCamera-{v}-{b}.ipa"
for attempt in range(6):
    try:
        with urllib.request.urlopen(BASE + "source.json", timeout=20) as f:
            doc = json.load(f)
        (app,) = [a for a in doc["apps"] if a.get("bundleIdentifier") == BUNDLE]
        require(
            app["downloadURL"] == app["versions"][0]["downloadURL"] == url, "public URL"
        )
        require(
            app["size"] == len(data) and app["versions"][0]["buildVersion"] == b,
            "public version",
        )
        with urllib.request.urlopen(url, timeout=30) as f:
            require(f.read(len(data) + 1) == data, "public IPA mismatch")
        print("Verified", url, hashlib.sha256(data).hexdigest())
        break
    except Exception:
        if attempt == 5:
            raise
        time.sleep(8)
