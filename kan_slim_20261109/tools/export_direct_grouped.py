"""Standalone analytic NumPy source/target formula, with signed components."""
from pathlib import Path
import inspect
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "pipeline/src"))
from interpretability.product_symbolic import val,matrix
from interpretability.separable_exploration import energy_values
from interpretability import direct_grouped_selection as model

WRAPPER='''
MODEL=json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))

def yield_ze(z,e):
    z,e=np.broadcast_arrays(z,e)
    ze=np.column_stack([z.ravel(),e.ravel()])
    prediction=target_predict(MODEL,ze) if "source" in MODEL else source_predict(MODEL,ze)
    return prediction.reshape(z.shape)

def components_ze(z,e):
    if "source" not in MODEL:
        raise ValueError("Components refer to target grouped weights")
    z,e=np.broadcast_arrays(z,e)
    a,b=target_components(MODEL,np.column_stack([z.ravel(),e.ravel()]))
    return a.reshape(z.shape),b.reshape(z.shape)
'''

def export(folder):
    folder=Path(folder)
    text="from pathlib import Path\nimport json\nimport numpy as np\n\n"
    for func in [val,matrix,energy_values,model.energy,model.source_predict,model.groups,
                 model.design,model.target_predict,model.target_components]:
        text+=inspect.getsource(func)+"\n\n"
    (folder / "formula_numpy.py").write_text(text+WRAPPER,encoding="utf-8")
    (folder / "FORMULA.txt").write_text(
        "Y = f_rest(Z)^T W_rest g(E) + f_osc(Z)^T W_osc g(E).\n"
        "Output is direct yield, not squared, clipped or normalized. Components are signed.\n"
        "Z atoms and E shapes are learned from direct GEF yields, then frozen in target fitting.\n"
        "Complete learned harmonic blocks with normalized frequency >=55 form the oscillatory candidate group.\n"
        "For combined/retained4 modes, z_bank defines the groupwise Z combinations.\n"
        "For atoms mode, each raw Z atom has its own E weights; group attribution sums the corresponding rows.\n"
        "All full-precision constants are in model.json; formula_numpy.py uses only NumPy and the standard library.\n",
        encoding="utf-8")

if __name__=="__main__":export(sys.argv[1])
