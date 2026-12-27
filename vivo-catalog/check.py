import json
from pathlib import Path
import sys
import tempfile
from publish import install, BUNDLE, require

data = Path(sys.argv[1]).read_bytes()
original = Path(sys.argv[2]).read_bytes()
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    source = root / "source.json"
    source.write_bytes(original)
    before = json.loads(original)
    first = install(root, data)
    result = source.read_bytes()
    after = json.loads(result)
    require(
        install(root, data) == first and source.read_bytes() == result,
        "repeating a publication changed the result",
    )
    for doc in (before, after):
        doc["apps"] = [x for x in doc["apps"] if x.get("bundleIdentifier") != BUNDLE]
    require(before == after, "other entries changed")
    try:
        install(root, b"broken")
    except Exception:
        require(source.read_bytes() == result, "bad input altered catalog")
    else:
        raise ValueError("invalid input accepted")
    print("Local simulation only", first)
