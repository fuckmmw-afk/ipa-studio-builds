"""Install a VivoCamera IPA into the existing fuckmmw.space catalog. Python 3.9+, Linux."""

import argparse
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import plistlib
import re
import stat
import sys
import tempfile
import zipfile

BASE = "https://fuckmmw.space/repo/"
BUNDLE = "com.fuckmmw.vivocamera"
DESCRIPTION = (
    "Камера для iPhone с локальной обработкой Vivo CNR. "
    "Сравнение с оригиналом и карта отклика GAN ViT после семи свёрток (слой 96). Экспорт журнала. "
    "Полная GAN ViT пока не входит в сборку. IPA требует подписи."
)
LIMIT = 128 * 1024 * 1024


def require(test, reason):
    if not test:
        raise ValueError(reason)


def inspect_ipa(data):
    require(0 < len(data) <= LIMIT, "IPA size")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        prefix = "Payload/VivoCamera.app/"
        names = z.namelist()
        require(
            len(names) == len(set(names))
            and all(
                n.startswith("Payload/") and ".." not in n.split("/") for n in names
            ),
            "IPA entries",
        )
        require(
            sum(x.file_size for x in z.infolist()) < 512 * 1024**2, "IPA expanded size"
        )
        require(z.testzip() is None, "IPA CRC")
        info = plistlib.loads(z.read(prefix + "Info.plist"))
        require(
            info["CFBundleIdentifier"] == BUNDLE
            and info["CFBundleExecutable"] == "VivoCamera"
            and prefix + "VivoCamera" in names,
            "wrong application",
        )
        require(
            any(n.endswith(".mlmodelc/coremldata.bin") for n in names),
            "no compiled models",
        )
        version, build, minimum = (
            info[k]
            for k in (
                "CFBundleShortVersionString",
                "CFBundleVersion",
                "MinimumOSVersion",
            )
        )
        require(
            all(re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", s) for s in (version, minimum))
            and re.fullmatch(r"[0-9]+", build),
            "invalid version",
        )
        date = datetime.date(
            *z.getinfo(prefix + "Info.plist").date_time[:3]
        ).isoformat()
    return version, build, minimum, date


def atomic(path, data, original=None):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
        temp = Path(t.name)
        try:
            t.write(data)
            t.flush()
            os.fchmod(
                t.fileno(),
                stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644,
            )
            os.fsync(t.fileno())
            if original is not None:
                require(path.read_bytes() == original, "catalog changed concurrently")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def install(root, data):
    version, build, minimum, date = inspect_ipa(data)
    root = root.resolve(strict=True)
    source = root / "source.json"
    require(source.is_file() and not source.is_symlink(), "missing regular source.json")
    with (root / ".vivocamera.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = source.read_bytes()
        doc = json.loads(before)
        require(
            doc.get("identifier") == "space.fuckmmw.repo"
            and doc.get("sourceURL") == BASE + "source.json",
            "wrong catalog",
        )
        apps = doc["apps"]
        matches = [a for a in apps if a.get("bundleIdentifier") == BUNDLE]
        require(len(matches) <= 1, "duplicate bundle")
        require(
            not any(
                a.get("name") == "Vivo Camera" and a.get("bundleIdentifier") != BUNDLE
                for a in apps
            ),
            "name collision",
        )
        app = (
            matches[0]
            if matches
            else dict(
                name="Vivo Camera",
                bundleIdentifier=BUNDLE,
                developerName="fuckmmw",
                subtitle="Камера с обработкой на iPhone",
                localizedDescription=DESCRIPTION,
                iconURL=BASE + "icons/default.png",
                tintColor="007AFF",
                category="utilities",
                versions=[],
                type=1,
            )
        )
        rel = f"ipa/{BUNDLE}/VivoCamera-{version}-{build}.ipa"
        dest = root / rel
        require(
            not (root / "ipa").is_symlink()
            and not dest.parent.is_symlink()
            and not dest.is_symlink(),
            "unexpected symlink",
        )
        url = BASE + rel
        versions = app["versions"]
        require(
            all(int(v["buildVersion"]) <= int(build) for v in versions), "older build"
        )
        existing = [v for v in versions if v["buildVersion"] == build]
        require(
            len(existing) <= 1
            and all(
                v["downloadURL"] == url and v["size"] == len(data) for v in existing
            ),
            "build conflict",
        )
        if dest.exists():
            require(dest.read_bytes() == data, "refusing to overwrite different IPA")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            atomic(dest, data)
        require(dest.read_bytes() == data, "IPA readback")
        if not existing:
            versions.insert(
                0,
                dict(
                    version=version,
                    buildVersion=build,
                    date=date,
                    localizedDescription=DESCRIPTION,
                    downloadURL=url,
                    size=len(data),
                    minOSVersion=minimum,
                ),
            )
            app.update(
                iconURL=BASE + "icons/" + BUNDLE + ".png",
                localizedDescription=DESCRIPTION,
                version=version,
                versionDate=date,
                versionDescription=DESCRIPTION,
                downloadURL=url,
                size=len(data),
            )
            if not matches:
                apps.insert(0, app)
            atomic(
                source,
                (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode(),
                before,
            )
        require(
            json.loads(source.read_bytes()) == doc and app["downloadURL"] == url,
            "catalog readback",
        )
        return {
            "downloadURL": url,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "build": build,
            "apps": len(apps),
            "tweaks": len(doc["tweaks"]),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, help="Existing directory containing source.json and ipa/"
    )
    parser.add_argument("ipa", nargs="?", default="-", help="IPA file or - for stdin")
    args = parser.parse_args()
    data = (
        sys.stdin.buffer.read(LIMIT + 1)
        if args.ipa == "-"
        else Path(args.ipa).read_bytes()
    )
    print(json.dumps(install(args.root, data), ensure_ascii=False))
