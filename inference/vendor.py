'''Downloads the browser libraries into web/vendor, so the site needs no CDN.   python -m inference.vendor
Pinned versions; every download is checked against the publisher's checksum.'''
import base64, hashlib, io, json, os, tarfile, urllib.request
from pathlib import Path

ORT, PYODIDE = "1.22.0", "0.28.3"
PACKAGES = ["numpy", "scipy", "scikit-image", "pandas", "pillow"]
# where the Python packages come from (only while running this script)
WHEELS = os.environ.get("WHEELS_URL", f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/")
OUT = Path("web/vendor")


def get(url):
    print("downloading", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


def npm(name, version, wanted, folder):
    '''Files of an npm package, after checking the tarball against the registry checksum.'''
    info = json.loads(get(f"https://registry.npmjs.org/{name}/{version}"))["dist"]
    data = get(info["tarball"])
    assert "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode() == info["integrity"], name
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for f in wanted:
            (folder / Path(f).name).write_bytes(tar.extractfile("package/" + f).read())


npm("onnxruntime-web", ORT, ["dist/ort.wasm.min.js", "dist/ort-wasm-simd-threaded.mjs", "dist/ort-wasm-simd-threaded.wasm"], OUT / "ort")
py = OUT / "pyodide"
npm("pyodide", PYODIDE, ["pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"], py)

norm = lambda n: n.lower().replace("_", "-")   # the lock file mixes the two spellings
lock = {norm(k): v for k, v in json.loads((py / "pyodide-lock.json").read_text())["packages"].items()}
todo, done = list(PACKAGES), set()
while todo:   # the packages and everything they depend on
    name = norm(todo.pop())
    if name in done:
        continue
    done.add(name)
    pkg = lock[name]
    data = get(WHEELS + pkg["file_name"])
    assert hashlib.sha256(data).hexdigest() == pkg["sha256"], name
    (py / pkg["file_name"]).write_bytes(data)
    todo += pkg["depends"]
print(f"done: {sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.0f} MB in {OUT}")
