"""Standalone direct-yield evaluator for the restored grouped dictionary."""
from pathlib import Path
import inspect
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline/src"))
from interpretability.product_symbolic import val, matrix

EVALUATOR = '''
MODEL = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))
SPEC = MODEL["source_formula"]
READOUT = np.asarray(MODEL["external_weights"])

def _features(z, e):
    z, e = np.broadcast_arrays(z, e)
    phi = matrix(SPEC["z"], (z.ravel()-47)/24)
    coefficient = np.asarray(SPEC["z_coeff"])
    g = matrix(SPEC["e"], (e.ravel()-7)/7)@np.asarray(SPEC["e_coeff"])
    selected = []
    offset = 0
    for i, block in enumerate(SPEC["z"]):
        width = len(block["trees"])
        if i in MODEL["oscillatory_term_indices"]:
            selected.extend(range(offset, offset+width))
        offset += width
    rest = [i for i in range(offset) if i not in selected]
    a = phi[:, rest]@coefficient[rest]
    b = phi[:, selected]@coefficient[selected]
    return z.shape, phi@coefficient, a, b, g

def yield_ze(z, e):
    shape, shared, rest, osc, g = _features(z, e)
    f = shared if MODEL["mode"] == "shared" else np.column_stack([rest, osc])
    d = np.einsum("ni,nj->nij", f, g).reshape(len(g), -1)
    return (d@READOUT.ravel()).reshape(shape)

def components_ze(z, e):
    shape, shared, rest, osc, g = _features(z, e)
    rank = SPEC["rank"]
    w1 = READOUT[:rank]
    w2 = w1 if MODEL["mode"] == "shared" else READOUT[rank:]
    d1 = np.einsum("ni,nj->nij", rest, g).reshape(len(g), -1)
    d2 = np.einsum("ni,nj->nij", osc, g).reshape(len(g), -1)
    return (d1@w1.ravel()).reshape(shape), (d2@w2.ravel()).reshape(shape)
'''


def export(folder):
    folder = Path(folder)
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    calibrated = model["source_formula"].get("output") == "identity"
    source_note = ("Source mixing coefficients were refitted in direct-yield space; all atom shapes are original.\n"
                   if calibrated else
                   "Source factors were originally fitted in latent amplitude space; removing the square changes the function space.\n")
    code = "from pathlib import Path\nimport json\nimport numpy as np\n\n"
    code += inspect.getsource(val)+"\n"+inspect.getsource(matrix)+"\n"+EVALUATOR
    (folder / "formula_numpy.py").write_text(code, encoding="utf-8")
    (folder / "FORMULA.txt").write_text(
        "Y(Z,E) = f_rest(Z)^T W_rest g(E) + f_osc(Z)^T W_osc g(E).\n"
        "DIRECT yield: there is no outer square, square-root target loss, clipping or normalization.\n"
        "In shared controls W_rest = W_osc.\n"
        "All 187 source constants are frozen during target transfer. Z has 25 scalar bases and E has 11;\n"
        "both were combined to four source functions. The complete Z blocks 4,6,12 form the oscillatory group.\n"
        "Both contributions are signed. This partition is not a unique physical attribution.\n"
        + source_note + "All precise constants and coefficients are in model.json; standalone evaluation is formula_numpy.py.\n",
        encoding="utf-8")


if __name__ == "__main__":
    export(sys.argv[1])
