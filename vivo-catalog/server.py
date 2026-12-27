"""Fixed-target adapter for this Store's state.json generator. Run with python3 -I."""

import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path("/var/www/repo")
BID = "com.fuckmmw.vivocamera"
BACKUP = Path("/var/backups/vivo-camera")
GENERATOR = Path("/root/work/scripts/repo.py")
STORE = ROOT / "state.json"
LIMIT = 128 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def inspect():
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    validator = module("validator", Path(__file__).with_name("publish.py"))
    print(json.dumps(validator.inspect_ipa(sys.stdin.buffer.read(LIMIT + 1))))


def publish():
    os.umask(0o077)
    os.chdir("/")
    signal.alarm(120)
    data = sys.stdin.buffer.read(LIMIT + 1)
    require(0 < len(data) <= LIMIT, "bad upload length")
    # Parse the provided package as the unprivileged account. No ZIP extraction.
    meta = subprocess.run(
        ["/usr/bin/python3", "-I", str(Path(__file__).resolve()), "inspect"],
        input=data,
        user="vivopublish",
        group="vivopublish",
        extra_groups=[],
        env={"LANG": "C.UTF-8"},
        stdout=subprocess.PIPE,
        timeout=30,
        check=True,
    )
    version, build, minimum, date = json.loads(meta.stdout)
    require(
        all(
            re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6}){0,2}", s)
            for s in (version, minimum)
        )
        and re.fullmatch(r"[0-9]{1,10}", build)
        and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date),
        "metadata",
    )
    gen = module("store_generator", GENERATOR)
    require(Path(gen.STATE) == STORE and Path(gen.WEB) == ROOT, "wrong generator")
    util = module("helper", Path(__file__).with_name("publish.py"))
    with (BACKUP / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = STORE.read_bytes()
        state = json.loads(saved)
        sources = {}
        gen.write_json = lambda path, value: sources.update({Path(path): value})
        gen.write_source(state)
        require(ROOT / "source.json" in sources, "missing source")
        before = {p: p.read_bytes() for p in sources}
        require(
            all(json.loads(before[p]) == v for p, v in sources.items()),
            "catalog diverges from generator",
        )
        app = state["apps"].setdefault(
            BID,
            dict(
                name="Vivo Camera",
                builds=[],
                subtitle="Камера с обработкой на iPhone",
                description=util.DESCRIPTION,
                category="photo-video",
            ),
        )
        history = app["builds"]
        name = f"VivoCamera-{version}-{build}.ipa"
        dest = ROOT / "ipa" / BID / name
        require(
            not dest.is_symlink() and dest.parent.resolve() == dest.parent,
            "invalid path",
        )
        require(
            all(int(v["build"]) <= int(build) for v in history), "refusing older build"
        )
        require(not dest.exists() or dest.read_bytes() == data, "conflicting bytes")
        current = [v for v in history if str(v["build"]) == build]
        require(
            not current
            or (
                len(current) == 1
                and current[0]["file"] == name
                and current[0]["size"] == len(data)
                and dest.exists()
            ),
            "version conflict",
        )
        if not current:
            require((ROOT / "icons" / (BID + ".png")).is_file(), "missing Vivo Camera icon")
            app.update(icon=True, description=util.DESCRIPTION)
            history.insert(
                0,
                dict(
                    version=version,
                    build=build,
                    date=date,
                    notes=util.DESCRIPTION,
                    file=name,
                    size=len(data),
                    minOS=minimum,
                ),
            )
            gen.write_source(state)
            require(set(sources) == set(before), "source list changed")
            for p, new in sources.items():
                previous = json.loads(before[p])

                def other(doc):
                    return dict(
                        doc,
                        apps=[a for a in doc["apps"] if a["bundleIdentifier"] != BID],
                    )

                require(other(previous) == other(new), "unexpected unrelated changes")
                require(
                    sum(a["bundleIdentifier"] == BID for a in new["apps"]) == 1,
                    "missing application",
                )
            backup = Path(tempfile.mkdtemp(prefix="before-" + build + "-", dir=BACKUP))
            shutil.copy2(STORE, backup / "state.json")
            for i, p in enumerate(before):
                shutil.copy2(
                    p,
                    backup
                    / (
                        "public.json"
                        if p == ROOT / "source.json"
                        else "personal-" + str(i) + ".json"
                    ),
                )
            require(
                STORE.read_bytes() == saved
                and all(p.read_bytes() == v for p, v in before.items()),
                "catalog busy",
            )
            if not dest.parent.exists():
                dest.parent.mkdir()
                dest.parent.chmod(0o755)
            if not dest.exists():
                util.atomic(dest, data)
            require(dest.read_bytes() == data, "IPA readback")
            payloads = {STORE: state, **sources}
            raw = {STORE: saved, **before}
            done = {}
            try:
                for p, doc in payloads.items():
                    new = json.dumps(doc, ensure_ascii=False, indent=2).encode()
                    util.atomic(p, new, raw[p])
                    done[p] = new
                    require(p.read_bytes() == new, "metadata readback")
            except Exception:
                for p in reversed(done):
                    if p.read_bytes() == done[p]:
                        util.atomic(p, raw[p], done[p])
                raise
        print("Published", name, hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["inspect"] and os.geteuid() != 0:
        inspect()
    elif len(sys.argv) == 1 and os.geteuid() == 0:
        try:
            publish()
        except Exception as exc:
            print("Store publication failed:", type(exc).__name__, file=sys.stderr)
            raise SystemExit(1)
    else:
        raise SystemExit(2)
