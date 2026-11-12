"""Self-contained NumPy evaluator for saved source/target models."""
from pathlib import Path
import inspect
import run_compact_source_study as study
from interpretability.product_symbolic import val,matrix

EVALUATOR=r'''
def energy(spec, e):
    e=np.asarray(e);u=e/14.;p=np.array(spec["energy_parameters"])
    name=spec["energy_family"];constant=np.ones(len(u))
    if name.startswith(("mlp","free")):
        free=name.startswith("free")
        hidden=[int(x) for x in name[4 if free else 3:].split("x")]
        widths=[1]+hidden+[3 if free else 2]
        h=(2*u-1).reshape(-1,1);i=0
        for layer in range(len(widths)-1):
            a,b=widths[layer:layer+2]
            w=p[i:i+a*b].reshape(a,b);i+=a*b;h=np.matmul(h,w)
            if layer<len(hidden):
                h=np.tanh(h+p[i:i+b]);i+=b
        return h if free else np.concatenate([constant[:,None],h],axis=1)
    if name=="linear_exp":return np.stack([constant,u,np.exp(-np.exp(p[0])*u)],axis=1)
    if name=="biexp":return np.stack([constant,np.exp(-np.exp(p[0])*u),np.exp(-np.exp(p[1])*u)],axis=1)
    if name=="birational":return np.stack([constant,1/(1+np.exp(p[0])*u),1/(1+np.exp(p[1])*u)],axis=1)
    if name=="logquad":
        v=np.log1p(np.exp(p[0])*u)/np.log1p(np.exp(p[0]))
        return np.stack([constant,v,v**2],axis=1)
    if name=="powerquad":
        a=np.exp(p[0]/3);v=((u+.001)**a-.001**a)/(1.001**a-.001**a)
        return np.stack([constant,v,v**2],axis=1)
    cols=[constant,u] if name=="linear_tanh" else [constant]
    for i in range(0,len(p),2):cols.append(np.tanh((2*u-1-p[i])/np.exp(p[i+1])))
    return np.stack(cols,axis=1)

MODEL=json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))

def yield_ze(z,e):
    z,e=np.broadcast_arrays(z,e);spec=MODEL.get("source",MODEL)
    phi=matrix(spec["z"],(z.ravel()-47)/24);g=energy(spec,e.ravel())
    if "source" not in MODEL:
        f=phi@np.array(spec["z_coeff"])
        latent=np.sum(f*g,axis=1)
    else:
        bank=np.array(MODEL["z_bank"])
        if MODEL["grouped"]:
            selected=[];offset=0
            for a in spec["z"]:
                n=len(a["trees"])
                if a["family"].endswith("harmonic") and a["parameters"][-1]>=55:
                    selected.extend(range(offset,offset+n))
                offset+=n
            rest=[i for i in range(offset) if i not in selected]
            f=np.concatenate([phi[:,rest]@bank[rest],phi[:,selected]@bank[selected]],axis=1)
        else:f=phi@bank
        # Preserve the trained contraction order. Ill-conditioned negative
        # controls can lose precision if this is reassociated as (F @ W)*G.
        weights=np.array(MODEL["weights"])
        features=np.einsum("ni,nj->nij",f,g).reshape(len(f),-1)
        latent=features@weights
    return (latent**2).reshape(z.shape)
'''


def export(folder):
    folder=Path(folder)
    text="from pathlib import Path\nimport json\nimport numpy as np\n\n"
    text+=inspect.getsource(val)+"\n"+inspect.getsource(matrix)+"\n"+EVALUATOR
    (folder/"formula_numpy.py").write_text(text,encoding="utf-8")
    data=study.read(folder/"model.json");source=data.get("source",data)
    lines=["Exact nested analytic model; all constants are stored in model.json.",
           "x=(Z-47)/24; u=E/14; output=latent^2.",
           "Energy family: "+source["energy_family"],
           "No spline fallback; tanh networks remain nested analytic expressions.",
           "Source: latent=(phi_Z @ C) dot g_E.",
           "Target: latent=F_Z^T W g_E; source shapes and energy weights fixed.",
           "Evaluator preserves the training contraction order; algebraic reassociation can lose precision for ill-conditioned negative controls.",
           "Dictionary grouping, when enabled, uses whole source harmonic atoms at normalized frequency >=55.",
           "This expression is not evidence of a unique physical decomposition."]
    (folder/"FORMULA.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
