"""Export local models as standalone NumPy expressions beside model.json."""
from pathlib import Path
import inspect
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline/src"))
from interpretability.product_symbolic import val, matrix

EVALUATOR = '''
MODEL = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))

def energy(spec, e):
    u = np.asarray(e)/4.
    if np.any(u < -2.5e-7) or np.any(u > 1.00000025):
        raise ValueError("Local model is defined only on 0--4 MeV")
    p = np.asarray(spec["energy_parameters"])
    f = spec["energy_family"]
    c = np.ones(len(u))
    if f == "linear": q = u
    elif f == "exponential": q = -np.expm1(-np.exp(p[0])*u)
    elif f == "rational": q = u/(1+np.exp(p[0])*u)
    elif f == "tanh": q = np.tanh((u-p[0])/np.exp(p[1]))
    elif f == "free4":
        hidden = np.tanh((2*u-1)[:, None]*p[:4]+p[4:8])
        return hidden@p[8:].reshape(4, 2)
    else: raise ValueError(f)
    return np.stack([c, q], axis=1)

def yield_ze(z, e):
    z, e = np.broadcast_arrays(z, e)
    spec = MODEL.get("source", MODEL)
    phi = matrix(spec["z"], (z.ravel()-47)/24)
    g = energy(spec, e.ravel())
    if "source" in MODEL:
        f = phi@np.asarray(MODEL["z_bank"])
        features = np.einsum("ni,nj->nij", f, g).reshape(len(f), -1)
        latent = features@np.asarray(MODEL["weights"])
    else:
        f = phi@np.asarray(spec["z_coeff"])
        latent = np.sum(f*g, axis=1)
    return (latent**2).reshape(z.shape)
'''


def export(folder):
    folder = Path(folder)
    code = "from pathlib import Path\nimport json\nimport numpy as np\n\n"
    code += inspect.getsource(val)+"\n"+inspect.getsource(matrix)+"\n"+EVALUATOR
    (folder / "formula_numpy.py").write_text(code, encoding="utf-8")
    (folder / "FORMULA.txt").write_text(
        "Domain: 0 <= E <= 4 MeV; x=(Z-47)/24, u=E/4.\n"
        "Y(Z,E) = [phi(Z)^T C g(E)]^2.\n"
        "The source g has exactly two components. At transfer, all Z and E shapes are frozen.\n"
        "Target C = z_bank @ reshape(weights, (number_of_bank_columns, 2)).\n"
        "All atom trees, constants, and matrix entries are stored at full precision in model.json.\n"
        "formula_numpy.py evaluates this literal expression and preserves training contraction order.\n"
        "No normalization, parity input, hard energy cutoff, or target regularization.\n"
        "The target interval 0.5--4 MeV is extrapolation from the two target anchor energies.\n",
        encoding="utf-8")


if __name__ == "__main__":
    export(sys.argv[1])
