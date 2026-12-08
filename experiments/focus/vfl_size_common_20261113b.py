"""Frozen, area-matched VFL experiment; shared CPU/GPU contracts."""
from pathlib import Path
import hashlib
import json
import shutil

from runtime import atomic_json, disk_reserve_gib

CODE = Path(__file__).resolve().parent
ROOT = Path('/storage/zjs/res/selection_v2/layers/vfl_size_20261113b')
RUNS = ROOT.parents[1]/'runs'
PY = '/storage/zjs/environ/conda-envs/ms-swift-env/bin/python'
MODEL = '/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
PROMPTS = {'chart': 'Reproduce the entire chart in this image as one compact, complete, executable Python program using matplotlib. Use figsize=(8,5), dpi=100. Match all visible text, colors, shapes, layout and positions, including the small context chart. Return only one final Python code block, preferably fewer than80 lines. Do not explain, repeat the program, or add alternative implementations or self-corrections. Use only matplotlib and numpy. For every axis, hide automatic tick labels using ax.set_xticks([]) and ax.set_yticks([]); draw each visible numeric or categorical label with ax.text or fig.text. Do not call set_xticklabels, set_yticklabels, plt.xticks or plt.yticks. A chart title is a separate text artist. Finish the program with plt.show().', 'web': 'Reproduce this entire webpage screenshot as one compact, complete HTML document with embedded CSS. Viewport800 by500. Match all visible text, colors, shapes, layout and positions. Use no external assets. Return only one final HTML document, preferably fewer than80 lines. Do not explain, repeat the document, or add alternative implementations or self-corrections. Close all tags and finish with </html>.'}
ATTRS = ['text', 'color', 'position', 'structure']
SIZES = dict(small=.002, medium=.008, large=.032)
CALIPER = .04
SHARDS = 2
FAMILIES = {
 'chart': ['vbars','hbars','line','area','step','scatter','errorbar','lollipop',
           'stem','stairs','pie','heatmap','box','violin','stack','bubble'],
 'web': ['catalog','sidebar','article','timeline','dashboard','table','profile','pricing',
         'faq','form','kanban','hero','calendar','invoice','search','gallery']}
SCRIPTS = ['vfl_size_common_20261113b.py','vfl_size_data_20261113b.py','vfl_size_gpu_20261113b.py','vfl_size_cpu_20261113b.py','vfl_size_assets_20261113b.py',
           'vfl_repeat_gpu.py','layer_study.py','layer_study_cpu.py','vfl_fine_metrics.py',
           'image_budget.py','/storage/zjs/code/eval_infer/vfl_swap.py',
           '/storage/zjs/code/eval_infer/treebleu.py',
           '/storage/zjs/code/eval_infer/treebleu_html.py']


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def budget():
    if shutil.disk_usage(ROOT).free < disk_reserve_gib()*2**30:
        raise RuntimeError('VFL size experiment: preserve20GiB; keep all existing task files')


def split_of(task, family):
    ordered = sorted(FAMILIES[task], key=lambda f: hashlib.sha256(
        ('vfl-size-20261111/'+task+'/'+f).encode()).hexdigest())
    return 'dev' if family in ordered[:8] else 'test'


def guard():
    p = read(ROOT/'protocol.json')
    for name, digest in p['scripts'].items():
        assert sha(CODE/name) == digest, ('Frozen VFL implementation changed', name)
    return p


def freeze_protocol():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT/'protocol.json').exists(): return guard()
    p = dict(version='vfl-size-20261113-v3', state='frozen_before_outcomes',
        model=MODEL, seed=42, prompts=PROMPTS,
        supersedes='/storage/zjs/res/selection_v2/layers/vfl_size_20261113/protocol.json',
        recovery='Image-only compact complete-program prompts and a generic manual-label coding instruction to avoid repeated invalid tick-label arrays; no reference values supplied; no code repair or GT prefix. All controls, dev scans and matched generation arms rerun; only reference assets/splits reused.',
        pilot_gate='All192 outputs evaluated; global and each domain complete-valid rate>=.75. Failure retains all outputs and blocks dev generation.', layers=list(range(36)), layer_indexing='zero-based language decoder',
        sizes=SIZES, area_definition='fraction of800x500 RGB pixels with max channel delta>8/255',
        area_caliper=CALIPER, residual_analysis='record exact area, bbox, RGB severity,448px and processor grid area',
        pairs=384, split_pairs=dict(dev=192,test=192), template_clusters_per_domain_per_split=8,
        pairing='same base scene and unchanged context across12 attribute/size conditions; both directions',
        source_scope='controlled synthetic scenes; shared generators; no natural Janus/Vinci generalization',
        input='448px longest edge, identical prompt/grid for local scan and free generation; no GT generation prefix',
        scan='original local flip_rate retained; aligned flip_rate and final-layer flip reported separately',
        early='boundary-only original scan L0..2 diagnostic; generation uses remaining donor DeepStack there; exclude0..2 from selection',
        selection='dev only:3-point zero-padded mean, max L3..35, first tie; shared across sizes and separate size peaks; candidate generation on dev then freeze metric-specific layers',
        generation=dict(max_new_tokens=8192,decode='greedy',cache=True,
            patch='one prefill vision-token swap then ordinary full-model autoregressive generation',
            layers='baseline,L6,L18,L30,union of dev attribute peaks within task; no test re-selection',
            truncation='retain full denominator, invalid complete output, report separately; any cap change reruns all matched arms in a new version'),
        metrics=['clip_fullcanvas','treebleu','text_char_score','text_exact_f1','numeric_f1',
                 'text_bbox_iou','roi_color_score','roi_pixel_score','context_pixel_score','model_property_equivalence'],
        judge=dict(model=MODEL,external_calls=0,role='auxiliary unpatched same-model judge; not independent proof',
            scope='fixed-scene target property and rendered behavior, not general program equivalence',
            calibration='16 positive alternative implementations and16 wrong-target negatives; balanced accuracy>=.875',
            blinding='no layer/split/size labels; deterministic randomized code order; control order reversal',
            unusable_if_failed=True),
        statistics=dict(unit='template cluster; average directions within each size; keep size strata separate; primary pooled16 test clusters across domains, per-domain8 exploratory',
            bootstrap=4000,seed=42,primary='per-size fixed dev layer donor preference vs baseline; shared layer response across sizes',
            cohorts='CLIP/TreeBLEU layer on structure perturbations, color layer on color perturbations, text layer on text perturbations; same scene/size matched; all metrics computed on every output',
            separation='require bidirectional paired metric-by-layer interaction and Holm correction; peaks alone insufficient',
            family=['CLIP vs text','TreeBLEU vs text','color vs text'],
            correction='Holm across27 pooled tests:3 metric families x3 area sizes x3 directional/interaction contrasts; domain tests descriptive',
            failure='all expected generated outputs included; render/truncation failure score0, evaluator failure abort'),
        scripts={name:sha(CODE/name) for name in SCRIPTS})
    atomic_json(ROOT/'protocol.json', p)
    return p


def submit(name, kind, script, argv, deps=()):
    spec = dict(kind=kind, gpus=int(kind=='gpu'), min_free_gib=20,
        depends_on=list(deps), argv=[PY,'-u',str(CODE/script)]+list(argv),
        monitor_stall_seconds=43200,
        monitor_progress_paths=['layers/vfl_size_20261113b/progress/*.json'],
        env=dict(PLAYWRIGHT_BROWSERS_PATH='/home/xzy/.cache/ms-playwright',
                 IMAGE_MIN_TOKEN_NUM='64',IMAGE_MAX_TOKEN_NUM='1024',
                 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
    path = RUNS/'queue'/(name+'.json')
    if path.exists(): assert read(path)==spec, name
    else: atomic_json(path,spec)
    return name
