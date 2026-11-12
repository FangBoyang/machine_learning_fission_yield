"""Make a verified, additional archive before any target-stage experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "pipeline/output/interpretability"

NOTES = """一阶段解析公式的解释记录（2026-10-20，二阶段开始前保存）

正式公式保持 selected_formula/formula.json 的全部精度和原样，不做下述近似替换。
x=(Z-47)/24，t=(E-7)/7；
Y(Z,E)=S(Z,E)^2，S=sum(r=1..4) f_r(x) g_r(t)。
四个乘法分支、有限秩以及平方非负输出是预设架构；并未预设奇偶输入、周期2、双峰数、
镜像对称或高能截止。候选搜索采用有限语法，而不是无限制表达式树搜索。
选中的完整公式含187个拟合常数：144个字典组合系数、43个形状常数。
Z轴25个基函数，E轴11个基函数。它们通过乘法耦合，不是仅将Z与E分别拟合再相加。

可作精确重组：A=z_coeff (25x4)，B=e_coeff (11x4)，M=A B^T；
S=sum_j phi_j(Z) h_j(E)，h_j(E)=sum_l M[j,l] psi_l(E)。
这是平方之前的振幅分解，不能把各项独立当成可相加的产额或唯一物理通道。

值得注意的电荷结构（以下宽度w按exp[-((Z-mu)/w)^2]定义，并非标准差）：
1. 有理包络乘谐波：mu=38.6308083173，w=3.59989677448，
   周期=2.00000761325个电荷。高斯包络乘谐波：mu=32.7323804246，
   w=1.37882595800，周期=2.00009694926。另一个高斯谐波的中心55.4908824162、
   宽度5.32524276069，周期2.03222756616。
   这些近周期2项由自由频率拟合得到，没有向网络提供奇偶标志。
2. 高斯与高斯乘线性项的中心约41.2704、52.2144，宽度约3.2077、1.8669。
   其他宽包络及谐波共同参与双峰、峰肩和谷区；这些中心不是最终产额峰位。
3. 一个宽高斯谐波中心13.4落在Z=23..71范围外且触及搜索边界。
   应视为区间内的拟合基函数，不能据此指认物理峰。
4. 固定Z包络的权重随E变；公式没有直接写出mu(E)或sigma(E)。

能量基函数包括常数、t^2、t^5，以及：
高斯/高斯乘t：中心5.02714、宽度4.88157 MeV；
有理式：中心12.12476、宽度4.58724 MeV；
有理式乘谐波：中心1.45480、宽度2.61049 MeV，谐波周期5.26505 MeV；
高斯/高斯乘t：中心1.06930、宽度1.69896 MeV；
高斯：中心7.89106、宽度1.87111 MeV。
没有选出一个统一的exp(-E/E0)衰减律或高能截止。此组合不保证奇偶在14MeV消失，
也不能把这些中心/频率直接解释成阈值或共振。

近周期2的事后解释：
n=Z-47为整数，omega=pi-delta时，
H(Z)[a(E) sin(omega*n)+b(E) cos(omega*n)]
约等于 (-1)^n H(Z)[b(E)-delta*a(E)*n]。
即“交替符号 × 局域包络 × 随能量变化的振幅”。
两项delta分别约1.1958822542e-5、1.5228015839e-4。
整数采样使正弦接近零、相应系数很大；最大Z字典组合系数约2053.93，
这是条件数/别名问题，不能按裸系数大小认定物理贡献。
此前只读计算在49个整数Z、141个能量上将上述两项作此近似：
产额最大差约9.58e-6，RMS差约1.74e-6。该近似没有用于正式交付或二阶段。

替换检验：
数值源GEF RMSE 0.0608717；公式GEF RMSE 0.0624704。
6860个未参与校准的源模型查询点：全局NRMSE 0.2610%，
最差能量切片0.3959%，预定六条固定Z曲线最大3.9901%，D3相对差1.5518%。
扩展全部49条固定Z曲线最差5.5379%在Z61，并非全部49条均通过5%。
这些是对数值源模型的替换保真度，不是独立目标物理验证。
源自身4/10MeV留出诊断RMSE 0.193717，仍差于线性插值0.144635。
仅有一个确定性的源模型；187个常数仍较复杂，物理机制解释与贡献分解尚未完成。
本归档不包含任何二阶段训练结果。
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preserve(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_dir() or destination.exists():
        raise ValueError("Source must exist and destination must be new")
    if source in destination.parents or destination in source.parents:
        raise ValueError("Archive and original must be separate sibling locations")
    completed = json.loads((source / "completion.json").read_text(encoding="utf-8"))
    assert completed["status"] == "complete" and completed["full_replacement_accepted"]
    files = sorted(p for p in source.rglob("*") if p.is_file())
    before = {p.relative_to(source).as_posix(): sha(p) for p in files}
    destination.mkdir(parents=True, exist_ok=False)
    copied = destination / "source_result"
    shutil.copytree(source, copied)
    for name, digest in before.items():
        assert sha(source / name) == digest
        assert sha(copied / name) == digest
    (destination / "FORMULA_NOTES.txt").write_text(NOTES, encoding="utf-8")
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        original=str(source), copied_result=str(copied),
        purpose="Additional immutable-by-convention snapshot before stage two",
        stage2_included=False, file_count=len(before), files_sha256=before,
        copied_files_identical=True, originals_unchanged=True,
        formula_notes_sha256=sha(destination / "FORMULA_NOTES.txt"),
    )
    (destination / "archive_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = destination.with_suffix(".zip")
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(destination))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name, digest in before.items():
            assert hashlib.sha256(z.read("source_result/" + name)).hexdigest() == digest
    archive.with_suffix(".zip.sha256").write_text(
        sha(archive) + "  " + archive.name + "\n", encoding="utf-8")
    return dict(snapshot=str(destination), zip=str(archive), files=len(before),
                source_formula_sha256=before["selected_formula/formula.json"],
                verified=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=BASE / "stage1_product_screen_20261020_01")
    parser.add_argument("--output", type=Path,
                        default=BASE / "stage1_product_preserved_20261020_01")
    args = parser.parse_args()
    print(json.dumps(preserve(args.source, args.output), ensure_ascii=False), flush=True)
