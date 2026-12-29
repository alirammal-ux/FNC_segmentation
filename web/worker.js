// Runs the network and the post-processing away from the page. Started by index.html.
let session, py;

const PY = `
import io, json, sys, zipfile
sys.path.insert(0, ".")
import numpy as np
from PIL import Image
from skimage import measure
from skimage.segmentation import find_boundaries
from inference.pipeline import Logistic, preprocess, postprocess_cells
meta = json.loads(meta_json)

def prepare(data):
    global img
    im = Image.open(io.BytesIO(data.to_py()))
    if im.format != "PNG": raise ValueError("not a PNG file")
    if im.size != (1600, 1200): raise ValueError(f"size is {im.width} x {im.height}, needs 1600 x 1200")
    if im.mode != "RGB": raise ValueError(f"colour mode is {im.mode}, needs 8-bit RGB")
    img = np.array(im)
    return preprocess(img, meta).ravel()

def analyse(prob):
    p = np.asarray(prob.to_py(), np.float32).reshape(img.shape[:2])
    labels = postprocess_cells(p, img, Logistic(meta["classifier"]))
    edge = find_boundaries(labels, mode="inner")
    edge[1:] |= edge[:-1].copy()          # 2 px wide outlines
    edge[:, 1:] |= edge[:, :-1].copy()
    rgba = np.zeros(labels.shape + (4,), np.uint8)
    rgba[edge] = (0, 255, 40, 255)
    cells = [[r.label, round(r.centroid[1], 1), round(r.centroid[0], 1), int(r.area)] for r in measure.regionprops(labels)]
    buf = io.BytesIO()
    Image.fromarray(labels.astype(np.uint16)).save(buf, "PNG")
    out = io.BytesIO()
    Image.fromarray(rgba).save(out, "PNG")
    white = io.BytesIO()
    Image.fromarray((labels > 0).astype(np.uint8) * 255).save(white, "PNG")
    return json.dumps(cells), out.getvalue(), buf.getvalue(), white.getvalue()

def make_zip(files):
    buf, used = io.BytesIO(), set()
    with zipfile.ZipFile(buf, "w") as z:   # PNGs are already compressed
        for name, image, outlines in files:
            stem = name.rsplit(".", 1)[0]
            new, k = stem, 2
            while new in used:             # same file name from different folders
                new, k = f"{stem}_{k}", k + 1
            used.add(new)
            picture = Image.open(io.BytesIO(bytes(image))).convert("RGBA")
            picture.alpha_composite(Image.open(io.BytesIO(bytes(outlines))))
            png = io.BytesIO()
            picture.convert("RGB").save(png, "PNG")
            z.writestr(f"{new}_outlines.png", png.getvalue())
    return buf.getvalue()
`;

async function init(base) {
  importScripts(base + "vendor/ort/ort.wasm.min.js", base + "vendor/pyodide/pyodide.js");
  ort.env.wasm.wasmPaths = base + "vendor/ort/";
  session = await ort.InferenceSession.create(base + "model.onnx");
  py = await loadPyodide({ indexURL: base + "vendor/pyodide/" });
  await py.loadPackage(["numpy", "scipy", "scikit-image", "pandas", "pillow"]);
  // the same .py files of the repository
  for (const path of ["inference/__init__.py", "inference/pipeline.py", "evaluation/object_classifier.py",
                      "evaluation/object_features.py", "evaluation/postprocess.py"]) {
    const res = await fetch(base + "../" + path);
    if (!res.ok) throw new Error("missing file " + path);
    py.FS.mkdirTree(path.split("/")[0]);
    py.FS.writeFile(path, await res.text());
  }
  py.globals.set("meta_json", await (await fetch(base + "meta.json")).text());
  py.runPython(PY);
}

async function analyse(buffer) {
  const input = py.globals.get("prepare")(new Uint8Array(buffer));
  const view = input.getBuffer("f32");
  const x = new ort.Tensor("float32", view.data.slice(), [1, 3, 1200, 1600]);
  view.release(); input.destroy();
  const out = await session.run({ image: x });
  const res = py.globals.get("analyse")(out.prob.data);
  const [json, overlay, labels, mask] = res.toJs(); res.destroy();
  return { cells: JSON.parse(json), overlay, labels, mask };
}

function zip(list) {
  const files = py.toPy(list), res = py.globals.get("make_zip")(files), bytes = res.toJs();
  res.destroy(); files.destroy();
  return bytes;
}

onmessage = async ({ data: { id, type, data, base } }) => {
  try {
    const result = type === "init" ? await init(base) : type === "analyse" ? await analyse(data) : zip(data);
    postMessage({ id, result });
  } catch (e) {
    postMessage({ id, error: String(e.message || e) });
  }
};
