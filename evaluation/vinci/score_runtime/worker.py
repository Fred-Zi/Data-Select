"""Per-example isolated score worker. /work is the only persisted writable mount."""

import ast, io, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

P = Path("/work")
ASSETS = Path("/opt/vinci")
b = sys.argv[1]
raw = (P / "response").read_text()


def fence(lang):
    m = re.search(r"```(?:" + lang + r")?\s*\n(.*?)```", raw, re.I | re.S)
    return m.group(1).strip() if m else raw.strip()


def defs(path, names, scope):
    nodes = [
        n
        for n in ast.parse(Path(path).read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(nodes, []), path, "exec"), scope)


def main():
    if b == "chem":
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator

        c = fence("python")
        sm = None
        try:
            for n in ast.walk(ast.parse(c)):
                if (
                    isinstance(n, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id.lower() == "smiles"
                        for t in n.targets
                    )
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                ):
                    sm = n.value.value
                    break
        except SyntaxError:
            pass
        if sm is None:
            m = re.search(
                r"""(?im)^\s*smiles\s*=\s*(?:["']([^"'\n]+)["']|([^\s#]+))""", c
            )
            if m:
                sm = m.group(1) or m.group(2)
        gt = Chem.MolFromSmiles((P / "truth").read_text())
        mol = Chem.MolFromSmiles(sm) if sm else None
        tan = 0.0
        if mol is not None and gt is not None:
            fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            tan = DataStructs.TanimotoSimilarity(
                fp.GetFingerprint(mol), fp.GetFingerprint(gt)
            )
        (P / "pred.py").write_text(c)
        try:
            executed = (
                subprocess.run(
                    [sys.executable, "/work/pred.py"],
                    timeout=40,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            executed = False
        return dict(
            valid_smiles=int(mol is not None),
            python_and_valid=int(executed and mol is not None),
            tanimoto=tan,
            invalid_reference=gt is None,
        )
    if b == "plot":
        import importlib.util, types

        # Use unmodified HELM math and compiler, strip only HELM logging/dependency-report imports.
        scope = dict(
            __file__=str(ASSETS / "metrics/utils_latex.py"),
            hlog=lambda *_: None,
            OptionalDependencyNotInstalled=ImportError,
            handle_module_not_found_error=lambda e, **kw: (_ for _ in ()).throw(e),
        )
        for file in ["utils_latex", "emd_utils"]:
            tree = ast.parse((ASSETS / "metrics" / (file + ".py")).read_text())
            tree.body = [
                n
                for n in tree.body
                if not (
                    isinstance(n, ast.ImportFrom)
                    and n.module
                    and n.module.startswith("helm.")
                )
            ]
            exec(compile(tree, file, "exec"), scope)
        try:
            gen, _ = scope["latex_to_image"](
                fence("(?:latex|tex|tikz)"), "/work", crop=True
            )
        except Exception as exc:
            cause = exc
            while cause is not None:
                if type(cause).__name__ in ("LatexBuildError", "LatexError"):
                    return dict(render=0, ems=0, error=str(exc)[-800:])
                cause = cause.__cause__ or cause.__context__
            raise
        ref = Image.open(P / "input.png").convert("RGB")
        gen = gen.convert("RGB")
        if gen.size != ref.size:
            gen = gen.resize(ref.size)
        col, _ = scope["get_most_frequent_color"](np.array(ref))
        base = Image.new(
            "RGB", ref.size, "white" if scope["to_gray"](col)[0] < 127 else "black"
        )
        emd = lambda i: scope["compute_emd_recursive"](
            i, ref, 0.5, (8, 8), 100, 0.001, False
        )
        return dict(render=1, ems=max(0.0, 1 - emd(gen) / emd(base)))
    if b == "svg":
        import cairosvg

        scope = dict(re=re, cairosvg=cairosvg)
        defs(
            str(ASSETS / "metrics/svg_eval.py"),
            {"fix_svg", "save_svg_and_convert_to_png"},
            scope,
        )
        m = re.search(r"<svg[^>]*>.*?</svg>", raw, re.S)
        tail = re.search(r"<svg[^>]*>.*", raw, re.S)
        svg = (
            m.group()
            if m
            else (
                scope["fix_svg"](tail.group())
                if tail
                else '<svg xmlns="http://www.w3.org/2000/svg" width="336" height="336"></svg>'
            )
        )
        path = scope["save_svg_and_convert_to_png"](svg, "/work/generated")
        if path is None:
            return dict(render=0)
        import torch, lpips
        from skimage.metrics import structural_similarity as ssim
        from transformers import CLIPProcessor, CLIPModel

        clip = ASSETS / "models/clip336"
        models = dict(
            np=np,
            torch=torch,
            Image=Image,
            ssim=ssim,
            lpips=lpips,
            lpips_model=lpips.LPIPS(net="alex").eval(),
            device="cpu",
            clip_model=CLIPModel.from_pretrained(clip, local_files_only=True).eval(),
            clip_processor=CLIPProcessor.from_pretrained(clip, local_files_only=True),
        )
        defs(ASSETS / "metrics/svg_eval.py", {"evaluate_images"}, models)
        with torch.inference_mode():
            s, _, distance, similarity = models["evaluate_images"](
                "/work/input.png", path
            )
        low = (float(s) + 1 - float(distance)) / 2
        return dict(
            render=1,
            ssim=float(s),
            lpips=float(distance),
            low=low,
            high=float(similarity),
            score=0.4 * low + 0.6 * float(similarity),
        )
    if b == "web":
        sys.setrecursionlimit(12000)
        Image.MAX_IMAGE_PIXELS = 288300000
        import web_blocks
        import clip
        from unittest.mock import patch

        # The upstream scorer loads CLIP at import. Read the pre-fetched OpenAI weights offline.
        upstream_load = clip.load
        with patch.object(
            clip,
            "load",
            lambda name, **kw: upstream_load(
                str(ASSETS / "models/clip/ViT-B-32.pt"), **kw
            ),
        ):
            from Design2Code.metrics.visual_score import visual_eval_v3_multi
        web_blocks.install()
        scope = {}
        defs(
            ASSETS / "Design2Code/Design2Code/prompting/gpt4v_utils.py",
            {"cleanup_response"},
            scope,
        )
        (P / "out/site.html").write_text(scope["cleanup_response"](raw.strip()))
        os.chdir(ASSETS / "Design2Code/Design2Code")
        _, _, vals = visual_eval_v3_multi(
            [["/work/out/site.html"], "/work/ref/site.html"]
        )[0]
        return dict(
            zip(["block", "text", "position", "color", "clip"], map(float, vals))
        )
    if b.startswith("chart"):
        (P / "chart2code").symlink_to(ASSETS / "ChartMimic/chart2code")
        from utils.evaluator.text_evaluator import TextEvaluator
        from utils.evaluator import text_evaluator as te
        from utils.evaluator.layout_evaluator import LayoutEvaluator
        from utils.evaluator.chart_type_evaluator import ChartTypeEvaluator
        from utils.evaluator.color_evaluator import ColorEvaluator
        import utils.evaluator.color_evaluator as ce

        ce.cpu_count = lambda: 2
        te.np = np
        # Exact maximum pair-sum, as in the official permutation loop; avoids factorial time.
        import inspect, textwrap
        from scipy.optimize import linear_sum_assignment

        method = textwrap.dedent(inspect.getsource(ColorEvaluator._calculate_metrics))
        start = method.index("    def calculate_similarity_parallel(")
        end = method.index("    # merge keys", start)
        method = (
            method[:start]
            + """    def calculate_similarity_parallel(a,b):
        if not a or not b:return 0.
        x,y=(a,b) if len(a)<=len(b) else (b,a)
        cost=np.array([[calculate_similarity_single(i,j) for j in y] for i in x])
        rows,cols=linear_sum_assignment(-cost)
        return cost[rows,cols].sum()
"""
            + method[end:]
        )
        local = dict(ce.__dict__, np=np, linear_sum_assignment=linear_sum_assignment)
        exec(method, local)
        ColorEvaluator._calculate_metrics = local["_calculate_metrics"]
        m = re.search(r"```python(.*?)```", raw, re.S)
        metrics = ["text", "layout", "type", "color"]
        if not m:
            return dict(execution=0, **dict.fromkeys(metrics, 0.0))
        c = re.sub(r"plt\.savefig\(.*\n*", "", m.group(1), flags=re.S)
        c = re.sub(r"plt.show\(.*\n*", "", c, flags=re.S)
        f = P / "out/gen.py"
        f.write_text(
            c.strip() + '\nplt.savefig("/work/out/generated.pdf",bbox_inches="tight")\n'
        )
        try:
            v = subprocess.run(
                [sys.executable, str(f)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=90,
            )
        except subprocess.TimeoutExpired:
            return dict(
                execution=0, error="render timeout", **dict.fromkeys(metrics, 0.0)
            )
        if v.returncode or not (P / "out/generated.pdf").is_file():
            return dict(execution=0, **dict.fromkeys(metrics, 0.0))
        subprocess.run(
            [
                "pdftoppm",
                "-scale-to",
                "1200",
                "-singlefile",
                "-png",
                "/work/out/generated.pdf",
                "/work/judge-render",
            ],
            check=True,
        )
        gold = next((P / "ref").glob("*.py"))
        out = dict(execution=1)
        for k, obj in zip(
            metrics,
            [
                TextEvaluator(use_position=False, use_axs=False),
                LayoutEvaluator(),
                ChartTypeEvaluator(),
                ColorEvaluator(),
            ],
        ):
            try:
                obj(generation_code_file=str(f), golden_code_file=str(gold))
            except ZeroDivisionError:
                if k != "color":
                    raise
                # Official prefix splits a named bar color ('blue') into ['b','l','u','e'].
                prefix = obj._get_prefix().replace(
                    "            if type(result) == list:\n                for line in result:",
                    "            if type(result) == list and not result:\n                in_decorator=False\n                return result\n            if type(result) == list:\n                for line in result:",
                )
                obj._get_prefix = lambda: prefix.replace(
                    "list(obj._original_facecolor)", "obj._original_facecolor"
                )
                os.environ["PYTHONHASHSEED"] = (
                    "42"  # ordered color deduplication must match across subprocesses
                )
                obj(generation_code_file=str(f), golden_code_file=str(gold))
            except FileNotFoundError as err:
                if not str(err.filename).endswith(".pdf"):
                    raise
            out[k] = float(obj.metrics["f1"])
        return out
    raise ValueError(b)


if __name__ == "__main__":
    result = main()
    (P / "result.json").write_text(json.dumps(result, allow_nan=False))
