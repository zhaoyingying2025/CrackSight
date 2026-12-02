import os, uuid, json, cv2, numpy as np, torch, time, re, base64, io, threading
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, send_file, render_template, Response, stream_with_context
from flask_cors import CORS
from ultralytics import YOLO
from datetime import datetime, timedelta
from src.measurement.crack_separator import CrackSeparator
from src.measurement.crack_measurement import CrackMeasurementEngine
from src.pipeline.engine import DetectionEngine, classify_detection
from src.audit.qwen_auditor import QwenAuditor
from src.audit.monitor_logger import MonitorSession, list_monitor_sessions
from src.scene import SceneClassifier, load_taxonomy, DEFAULT_TAXONOMY_PATH
# S2-S5 可信性保障模块（独立，不介入现有检测主流程）
from src.trust import TrustEvaluator
from src.trust.semantic_c2 import SemanticC2Collector
from src.trust.failure_injection import build_injection_suite, make_contradictory_semantic
from src.trust.store import EvidenceStore
from src.trust.batch_aggregate import check_batch_connectivity
from src.audit.report_generator import prepare_vlm_reports
from src.ledger import LedgerStore

app = Flask(__name__, template_folder="../templates", static_folder="../static")
_cors_origins = [
    origin.strip()
    for origin in os.environ.get(
        "CRACKSIGHT_CORS_ORIGINS",
        "http://127.0.0.1:5001,http://localhost:5001",
    ).split(",")
    if origin.strip()
]
CORS(app, resources={r"/api/*": {"origins": _cors_origins}})

_BASE = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = str(_BASE / "uploads")
RESULT_FOLDER = str(_BASE / "results")
REPORT_FOLDER = str(_BASE / "reports")
LOG_FOLDER = str(_BASE / "logs")
MODEL_PATH = str(_BASE / "runs/segment/runs/segment/crack_det-12/weights/best.pt")
FALLBACK_MODEL = str(_BASE / "yolo26s-seg.pt")
MODEL_PROFILES = {
    # Historical v3 compatibility profiles.  The evidence package and the
    # disclosure explicitly distinguish these two weights.
    "patent_v3": str(_BASE / "runs/segment/runs/segment/crack_det-12/weights/best.pt"),
    "patent_detection": str(_BASE / "runs/segment/runs/segment/crack_det_optimized-2/weights/best.pt"),
    "optimized": str(_BASE / "runs/segment/runs/segment/crack_det_optimized-2/weights/best.pt"),
}
MODEL_PROFILE = os.environ.get("CRACKSIGHT_MODEL_PROFILE", "optimized").strip().lower()
MODEL_PATH = os.environ.get(
    "CRACKSIGHT_MODEL_PATH",
    MODEL_PROFILES.get(MODEL_PROFILE, MODEL_PROFILES["optimized"]),
)
SCALE_MM_PER_PX = float(os.environ.get("CRACKSIGHT_SCALE_MM_PER_PX", "0.1"))
MASK_COORDINATE_SPACE = os.environ.get(
    "CRACKSIGHT_MASK_COORDINATE_SPACE", "original"
).strip().lower()
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

def allowed_file(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS

def allowed_video(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in VIDEO_EXTENSIONS


def resolve_upload_artifact(value: str) -> str:
    """Resolve a client-provided upload path inside UPLOAD_FOLDER only."""
    if not value:
        raise ValueError("empty upload path")
    root = Path(UPLOAD_FOLDER).resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("upload path is outside the managed upload directory")
    return str(resolved)

def _pick_device():
    """选择推理设备。GPU 初始化失败（如驱动抖动）时自动降级 CPU，保证服务可用。"""
    import os as _os
    if _os.environ.get("CRACKSIGHT_FORCE_CPU") == "1":
        print("Forced CPU mode via CRACKSIGHT_FORCE_CPU")
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "cuda"
        print("CUDA not available, using CPU")
        return "cpu"
    except Exception as e:
        print(f"CUDA init failed ({e}), falling back to CPU")
        return "cpu"

device = _pick_device()
print(f"Loading model on {device}...")
if os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH)
else:
    model = YOLO(FALLBACK_MODEL)
model.to(device)
separator = CrackSeparator()
measurement_engine = CrackMeasurementEngine(scale_mm_per_px=SCALE_MM_PER_PX)

auditor = None
if device == "cuda":
    try:
        print("Loading Qwen3-VL-2B local model...")
        # 本地模型目录：默认 D:\models\Qwen3-VL-2B-Instruct，
        # 可用环境变量 CRACKSIGHT_QWEN_PATH 覆盖（换机器时无需改代码）。
        qwen_model_path = os.environ.get("CRACKSIGHT_QWEN_PATH",
                                         r"D:\models\Qwen3-VL-2B-Instruct")
        auditor = QwenAuditor(model_path=qwen_model_path, device=device)
        auditor.load_model()
        print("Qwen3-VL-2B loaded successfully!")
    except Exception as e:
        print(f"Qwen3-VL-2B local model load failed (continuing without VLM): {e}")
        auditor = None
else:
    print("CPU mode: skipping Qwen-VL local model (requires CUDA)")

# ---------- 场景识别（与裂隙检测正交；失败则静默降级，不影响主流程） ----------
scene_classifier = None
try:
    _taxonomy = load_taxonomy()
    if auditor is not None:
        def _vlm_infer(pil_image, prompt, max_new_tokens=256):
            """把 QwenAuditor 的通用推理能力包装成 SceneClassifier 需要的回调。"""
            return auditor.generate_text(
                pil_image, prompt,
                system_prompt="你是一名基础设施与岩土工程巡检专家，回答简洁准确。",
                max_new_tokens=max_new_tokens,
                temperature=0.2,
            )

        scene_classifier = SceneClassifier(_taxonomy, infer_fn=_vlm_infer, backend_name="Qwen3-VL-2B 零样本")
        print(f"Scene classifier ready: {len(scene_classifier.labels)} classes -> {scene_classifier.labels}")
    else:
        print("Scene classifier disabled: VLM not available (scene recognition needs the local VLM)")
except Exception as e:
    print(f"Scene classifier init failed (continuing without scene recognition): {e}")


def imread_unicode(path):
    """cv2.imread for paths containing non-ASCII characters.

    OpenCV's imread/imwrite go through the Windows ANSI code page, so a project
    living under e.g. ``D:\\唐宏\\...`` fails to load when the process runs in
    UTF-8 mode. Reading the bytes first and decoding in memory has no such
    limitation (and is the same speed).
    """
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
        if buffer.size == 0:
            return None
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imread_unicode_bytes(buffer_bytes):
    """从字节流解码图像（可信性评估端点用，避免重复落盘）。"""
    try:
        buf = np.frombuffer(buffer_bytes, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path, image, params=None):
    """cv2.imwrite counterpart of :func:`imread_unicode`."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buffer = cv2.imencode(ext, image, params or [])
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buffer.tobytes())
    return True


# classify_detection now lives in src/pipeline/engine.py so the serving routes,
# the CLI and the tests share one set of thresholds; it is imported above.


# ---------- 检测管线 ----------
# 单例引擎：/api/detect、/api/redetect 以及视频/摄像头逐帧量测全部走同一条
# 代码路径（分离时跳过重复的几何特征计算，测量只算高级方法）。
engine = DetectionEngine(
    model=model,
    separator=separator,
    device=device,
    scale_mm_per_px=SCALE_MM_PER_PX,
    mask_coordinate_space=MASK_COORDINATE_SPACE,
    auditor=auditor,
    scene_classifier=scene_classifier,
    result_folder=RESULT_FOLDER,
    report_folder=REPORT_FOLDER,
)

# ---------- 检测历史记录 ----------
HISTORY_FILE = str(_BASE / "logs" / "detection_history.json")
_history_lock = threading.RLock()

def _load_history():
    with _history_lock:
        if not os.path.exists(HISTORY_FILE):
            return []
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

def _save_history(records):
    with _history_lock:
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        tmp_path = f"{HISTORY_FILE}.tmp-{uuid.uuid4().hex}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, HISTORY_FILE)

def add_history_record(record):
    with _history_lock:
        records = _load_history()
        records.insert(0, record)
        _save_history(records[:200])

def make_history_record(filename, detections, total_separated, cls, report_url, summary_url, result_image, source, original_image=None, scene=None):
    scene = scene or {}
    return {
        "id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "num_detections": len(detections),
        "total_separated": total_separated,
        "category": cls["category"],
        "severity_score": cls["severity_score"],
        "classification_reason": cls["reason"],
        "report_url": report_url,
        "summary_url": summary_url,
        "result_image": result_image,
        "original_image": original_image,
        "source": source,
        "scene": scene.get("label") or "",
        "scene_key": scene.get("key") or "",
        "sub_scene": scene.get("sub_scene") or "",
        "scene_confidence": scene.get("confidence"),
    }

# ---------- 病害台账（点位 → 检测批次 → 病害轨迹） ----------
# 与 detection_history.json 的"按次流水账"并存：历史记录回答"这次检出什么"，
# 台账回答"同一处病害这段时间怎么变"。台账写入失败不影响检测结果返回。
LEDGER_FILE = str(_BASE / "logs" / "ledger.json")
ledger_store = LedgerStore(LEDGER_FILE)


def record_ledger_batch(site_id, filename, detections, outcome, image, source, original_image=None):
    """把一次检测写入台账，返回台账摘要；未指定点位或写入失败时返回 None。"""
    if not site_id:
        return None
    try:
        cls = outcome.classification or {}
        return ledger_store.record_batch(
            site_id=site_id,
            detections=detections,
            image_width=int(image.shape[1]),
            image_height=int(image.shape[0]),
            filename=filename,
            source=source,
            original_image=original_image,
            result_image=f"/results/{outcome.result_image}" if outcome.result_image else None,
            report_url=outcome.report_url,
            summary_url=outcome.summary_url,
            category=cls.get("category"),
            severity_score=cls.get("severity_score"),
            classification_reason=cls.get("reason"),
            scene=(outcome.scene or {}).get("label"),
        )
    except Exception as e:
        print(f"Ledger record failed: {e}")
        return None

@app.errorhandler(413)
def req_too_large(e):
    return jsonify({"error": "文件大小超过限制(最大16MB)"}), 413

@app.errorhandler(500)
def srv_error(e):
    return jsonify({"error": "服务器内部错误，请稍后重试"}), 500

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "device": device,
        "model_loaded": model is not None,
        "model_profile": MODEL_PROFILE,
        "model_path": MODEL_PATH,
        "mask_coordinate_space": MASK_COORDINATE_SPACE,
        "vlm_configured": auditor is not None,
        "scale_mm_per_px": SCALE_MM_PER_PX,
        "timestamp": datetime.now().isoformat(),
    })

@app.route("/api/history")
def api_history():
    limit = int(request.args.get("limit", "30"))
    records = _load_history()
    return jsonify({"success": True, "records": records[:limit]})

@app.route("/api/stats")
def api_stats():
    records = _load_history()
    total = len(records)
    categories = {}
    for r in records:
        c = r.get("category", "无裂隙")
        categories[c] = categories.get(c, 0) + 1
    return jsonify({"success": True, "total_detections": total, "categories": categories})

# ---------- 病害台账 API ----------
@app.route("/app/ledger")
def app_ledger():
    return render_template("ledger.html")


@app.route("/api/ledger/sites", methods=["GET", "POST"])
def api_ledger_sites():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        try:
            site = ledger_store.create_site(
                data.get("name", ""),
                data.get("stake", ""),
                data.get("project", ""),
                data.get("note", ""),
            )
        except ValueError as e:
            return jsonify({"success": False, "error": str(e)}), 400
        return jsonify({"success": True, "site": site})
    return jsonify({"success": True, "sites": ledger_store.list_sites()})


@app.route("/api/ledger/sites/<site_id>", methods=["GET", "DELETE"])
def api_ledger_site(site_id):
    if request.method == "DELETE":
        ok = ledger_store.delete_site(site_id)
        if not ok:
            return jsonify({"success": False, "error": "点位不存在"}), 404
        return jsonify({"success": True})
    detail = ledger_store.get_site(site_id)
    if detail is None:
        return jsonify({"success": False, "error": "点位不存在"}), 404
    return jsonify({"success": True, **detail})


@app.route("/")
def index():
    return render_template("landing.html")

@app.route("/app")
def app_index():
    return render_template("index.html", page="image")

@app.route("/app/image")
def app_image():
    return render_template("index.html", page="image")

@app.route("/app/video")
def app_video():
    return render_template("index.html", page="video")

@app.route("/app/camera")
def app_camera():
    return render_template("index.html", page="camera")

@app.route("/test_samples/<filename>")
def test_sample_file(filename):
    return send_from_directory(str(_BASE / "test_samples"), filename)

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route("/results/<filename>")
def result_file(filename):
    return send_from_directory(RESULT_FOLDER, filename)

@app.route("/reports/<filename>")
def report_file(filename):
    return send_from_directory(REPORT_FOLDER, filename)

@app.route("/view_report/<filename>")
def view_report(filename):
    filepath = os.path.join(REPORT_FOLDER, filename)
    if not os.path.exists(filepath):
        return "报告文件不存在", 404
    embed = request.args.get("embed", "0") == "1"
    theme = "dark" if request.args.get("theme", "light") == "dark" else "light"
    with open(filepath, "r", encoding="utf-8") as f:
        md = f.read()
    html_body = _md_to_html(md)
    head = (
        '<!DOCTYPE html><html lang="zh-CN" class="%s"><head><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>裂隙分析报告</title><style>%s</style></head>'
        % (theme, _report_css(theme, embed))
    )
    if embed:
        return head + '<body><div class="card">' + html_body + '</div></body></html>'
    return (
        head
        + '<body><div class="wrap">'
        + '<nav><a href="/app">&larr; 返回检测页面</a></nav>'
        + '<div class="card">' + html_body + '</div></div></body></html>'
    )


def _report_download_name(filename):
    """把内部报告文件名映射为便于识别的中文下载名。"""
    stem = os.path.splitext(filename)[0]
    ts = ""
    m = re.search(r"(\d{8})_(\d{6})$", stem)
    if m:
        ts = "_%s_%s" % (m.group(1), m.group(2))
    if stem.startswith("crack_report_summary_"):
        return "裂隙检测报告_精简版%s.md" % ts
    if stem.startswith("crack_report_"):
        return "裂隙检测报告_详细版%s.md" % ts
    if stem.startswith("monitor_report_video_"):
        return "裂隙监控报告_视频%s.md" % ts
    if stem.startswith("monitor_report_camera_"):
        return "裂隙监控报告_摄像头%s.md" % ts
    return filename


@app.route("/download_report/<filename>")
def download_report(filename):
    """下载报告：默认输出自带样式的单文件 HTML（可直接阅读 / 打印为 PDF），format=md 输出原始 Markdown。"""
    if "/" in filename or "\\" in filename or filename.startswith(".") or ".." in filename:
        return jsonify({"error": "非法文件名"}), 400
    filepath = os.path.join(REPORT_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "报告文件不存在"}), 404

    friendly = _report_download_name(filename)
    fmt = (request.args.get("format", "html") or "html").lower()
    if fmt == "md":
        return send_file(filepath, as_attachment=True, download_name=friendly, mimetype="text/markdown")

    with open(filepath, "r", encoding="utf-8") as f:
        md = f.read()
    title = os.path.splitext(friendly)[0]
    html = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>%s</title><style>%s</style></head>'
        '<body><div class="wrap"><div class="card">%s</div></div></body></html>'
        % (title, _report_css("light", embed=False), _md_to_html(md))
    )
    return send_file(
        io.BytesIO(html.encode("utf-8")),
        as_attachment=True,
        download_name=os.path.splitext(friendly)[0] + ".html",
        mimetype="text/html",
    )


def _md_to_html(md):
    lines = md.split("\n")
    html = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            html += "<p>" if html and not html.endswith("</p>\n") and not html.endswith("\n") else ""
            # skip empty lines that create double <br>
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            code = "\n".join(code_lines)
            html += f"<pre><code>{_escape(code)}</code></pre>\n"
            i += 1
            continue

        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            html += _render_table(table_lines)
            continue

        if stripped.startswith("> "):
            quote_lines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                quote_lines.append(lines[i].strip()[2:])
                i += 1
            html += f"<blockquote>{'<br>'.join(_escape(q) for q in quote_lines)}</blockquote>\n"
            continue

        if stripped.startswith("---"):
            html += "<hr>\n"
            i += 1
            continue

        if stripped.startswith("!"):
            mm = re.match(r"!\[([^\]]*)\]\(([^)\s]+)\)", stripped)
            if mm:
                html += ('<p><img src="%s" alt="%s" '
                         'style="max-width:100%%;border-radius:10px;border:1px solid #e3e9f2;'
                         'display:block;margin:10px 0;background:#fff"></p>\n'
                         % (_escape(mm.group(2)), _escape(mm.group(1))))
                i += 1
                continue

        if stripped.startswith("## "):
            html += f"<h2>{_escape(stripped[3:])}</h2>\n"
            i += 1
            continue

        if stripped.startswith("# "):
            html += f"<h1>{_escape(stripped[2:])}</h1>\n"
            i += 1
            continue

        if stripped.startswith("### "):
            html += f"<h3>{_escape(stripped[4:])}</h3>\n"
            i += 1
            continue

        # unordered list
        if stripped.startswith("- ") or stripped.startswith("* "):
            list_items = []
            while i < len(lines):
                s = lines[i].strip()
                if s.startswith("- ") or s.startswith("* "):
                    list_items.append(_inline_markdown(s[2:]))
                    i += 1
                elif not s:
                    i += 1
                    break
                else:
                    break
            html += "<ul>\n" + "\n".join(f"<li>{item}</li>" for item in list_items) + "\n</ul>\n"
            continue

        if stripped.startswith("1. ") or stripped.startswith("2. ") or stripped.startswith("3. ") or stripped.startswith("4. "):
            list_items = []
            while i < len(lines):
                s = lines[i].strip()
                if re.match(r"^\d+\.\s", s):
                    list_items.append(_inline_markdown(re.sub(r"^\d+\.\s+", "", s)))
                    i += 1
                elif not s:
                    i += 1
                    break
                else:
                    break
            html += "<ol>\n" + "\n".join(f"<li>{item}</li>" for item in list_items) + "\n</ol>\n"
            continue

        html += f"<p>{_inline_markdown(stripped)}</p>\n"
        i += 1

    return html

def _escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

_SEV_CLS = {"危急": "sev-crisis", "严重": "sev-severe", "中等": "sev-mid", "轻微": "sev-mild", "无裂隙": "sev-none"}

def _sev_css(theme="light"):
    """严重度徽章配色，跟随报告主题。"""
    if theme == "dark":
        palette = {
            "sev-crisis": ("#f87171", "rgba(248,113,113,.18)"),
            "sev-severe": ("#fb923c", "rgba(251,146,60,.18)"),
            "sev-mid": ("#f0b34a", "rgba(240,179,74,.18)"),
            "sev-mild": ("#3ddc9a", "rgba(61,220,154,.16)"),
            "sev-none": ("#94a3b8", "rgba(148,163,184,.16)"),
        }
    else:
        palette = {
            "sev-crisis": ("#dc2626", "rgba(220,38,38,.12)"),
            "sev-severe": ("#ea580c", "rgba(234,88,12,.13)"),
            "sev-mid": ("#b45309", "rgba(180,83,9,.15)"),
            "sev-mild": ("#0f9d6e", "rgba(15,157,110,.13)"),
            "sev-none": ("#64748b", "rgba(100,116,139,.12)"),
        }
    rules = []
    for cls, (fg, bg) in palette.items():
        rules.append(
            ".%s{display:inline-block;padding:1px 10px;border-radius:20px;font-weight:700;"
            "color:%s;background:%s;font-size:.85em}" % (cls, fg, bg)
        )
    return "\n".join(rules) + "\n"


def _report_theme_tokens(theme):
    """报告页配色令牌，随应用深浅色主题切换。"""
    if theme == "dark":
        return dict(bg="#141c2b", fg="#e9eef8", sub="#a8b5ca", muted="#8291a9",
                    line="#26314a", head="#1b2436", accent="#5d92ff", quote="#182131",
                    code="#1e2940", pre="#111826", even="#182131", page="#0c111c",
                    scroll="#36445f")
    return dict(bg="#ffffff", fg="#16202e", sub="#4d5c76", muted="#66748a",
                line="#e3e9f2", head="#f4f7fc", accent="#2972f4", quote="#f8f9ff",
                code="#f1f3f5", pre="#f6f8fc", even="#fafbfc", page="#f0f2f5",
                scroll="#cdd8e8")


def _report_css(theme="light", embed=True):
    t = _report_theme_tokens(theme)
    body_bg = "transparent" if embed else t["page"]
    body_pad = "8px" if embed else "0"
    card_pad = "20px" if embed else "36px"
    css = f"""\
html{{color-scheme:{'dark' if theme == 'dark' else 'light'}}}
*{{margin:0;padding:0;box-sizing:border-box}}
::-webkit-scrollbar{{width:10px;height:10px}}
::-webkit-scrollbar-track{{background:transparent}}
::-webkit-scrollbar-thumb{{background:{t['scroll']};border-radius:6px;border:2px solid transparent;background-clip:content-box}}
*{{scrollbar-color:{t['scroll']} transparent;scrollbar-width:thin}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',Roboto,sans-serif;
background:{body_bg};color:{t['fg']};line-height:1.7;padding:{body_pad}}}
.card{{background:{t['bg']};border-radius:{'12px' if embed else '16px'};padding:{card_pad}}}"""
    if not embed:
        css += f"""
.wrap{{max-width:880px;margin:0 auto;padding:20px}}
nav{{text-align:center;margin-bottom:14px}}
nav a{{display:inline-flex;align-items:center;gap:6px;padding:8px 20px;background:{t['bg']};color:{t['accent']};
border-radius:50px;text-decoration:none;font-weight:600;font-size:.86rem;box-shadow:0 2px 12px rgba(0,0,0,.12)}}"""
    css += f"""
h1{{font-size:1.42rem;color:{t['accent']};border-bottom:2px solid {t['line']};padding-bottom:10px;margin-bottom:16px}}
h2{{font-size:1.12rem;color:{t['fg']};margin-top:22px;margin-bottom:10px}}
h3{{font-size:.96rem;color:{t['sub']};margin-top:18px;margin-bottom:6px}}
p{{margin:5px 0}}
table{{width:100%;border-collapse:collapse;margin:10px 0;font-size:.85rem}}
th,td{{padding:7px 10px;text-align:left;border:1px solid {t['line']}}}
th{{background:{t['head']};font-weight:600}}
tr:nth-child(even) td{{background:{t['even']}}}
ul,ol{{padding-left:19px;margin:7px 0}}
li{{margin:3px 0}}
strong{{color:{t['fg']}}}
hr{{border:none;border-top:1px solid {t['line']};margin:18px 0}}
blockquote{{border-left:4px solid {t['accent']};margin:10px 0;padding:7px 14px;background:{t['quote']};
border-radius:0 8px 8px 0;color:{t['sub']};font-size:.85rem}}
code{{background:{t['code']};padding:2px 5px;border-radius:4px;font-size:.82rem}}
pre{{background:{t['pre']};padding:12px;border-radius:8px;overflow-x:auto;font-size:.82rem;margin:8px 0}}
"""
    return css + _sev_css(theme)


def _inline_markdown(text):
    text = _escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(
        r"「(危急|严重|中等|轻微|无裂隙)」",
        lambda m: f'<span class="{_SEV_CLS[m.group(1)]}">「{m.group(1)}」</span>',
        text,
    )
    return text

def _render_table(rows):
    if len(rows) < 2:
        return ""
    headers = [h.strip() for h in rows[0].strip("|").split("|")]
    data_rows = []
    for row in rows[2:]:
        cols = [c.strip() for c in row.strip("|").split("|")]
        data_rows.append(cols)
    html = "<table><thead><tr>" + "".join(f"<th>{_inline_markdown(h)}</th>" for h in headers) + "</tr></thead><tbody>\n"
    for row in data_rows:
        cells = []
        for c in row:
            if c in _SEV_CLS:
                cells.append(f'<td><span class="{_SEV_CLS[c]}">{_inline_markdown(c)}</span></td>')
            else:
                cells.append(f"<td>{_inline_markdown(c)}</td>")
        html += "<tr>" + "".join(cells) + "</tr>\n"
    html += "</tbody></table>\n"
    return html

def _build_video_frame_markdown(rec, source_name):
    """把视频某帧的检测记录渲染为 Markdown 报告（与图片检测同结构）。"""
    frame = rec.get("frame_idx", 0)
    cat = rec.get("category", "无裂隙")
    score = rec.get("severity_score", 0)
    reason = rec.get("reason", "")
    cracks = rec.get("cracks") or []
    lines = []
    lines.append("# 裂隙检测报告 · 视频帧 #%d" % frame)
    lines.append("")
    lines.append("**来源**：%s" % (source_name or "视频文件"))
    lines.append("**帧号**：#%d" % frame)
    lines.append("")
    lines.append("## 严重度研判")
    lines.append("")
    lines.append("- **裂隙分类**：「%s」" % cat)
    lines.append("- **严重程度**：%s / 100" % score)
    lines.append("- **研判依据**：%s" % (reason or "-"))
    lines.append("")
    lines.append("## 裂隙尺寸明细")
    lines.append("")
    if not cracks:
        lines.append("本帧未检出裂隙区域。")
    else:
        lines.append("| # | 宽度(mm) | 长度(mm) | 方向(°) | 方法 |")
        lines.append("|---|---------|---------|---------|------|")
        for i, c in enumerate(cracks, 1):
            lines.append("| %d | %s | %s | %s | %s |" % (
                i,
                c.get("width_mm", "-"),
                c.get("length_mm", "-"),
                c.get("dip_angle_deg", "-"),
                c.get("method", "-"),
            ))
    lines.append("")
    if rec.get("image_url"):
        lines.append("![检测画面](%s)" % rec["image_url"])
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*本报告由裂隙智检系统逐帧自动生成，供工程技术人员参考。*")
    return "\n".join(lines)

@app.route("/api/video/frame_report")
def video_frame_report():
    """按 manifest + 帧号渲染某帧的裂隙报告（embed=1 供右侧 iframe 内嵌）。"""
    manifest = request.args.get("manifest", "")
    try:
        frame = int(request.args.get("frame", "-1"))
    except Exception:
        frame = -1
    embed = request.args.get("embed", "0") == "1"
    theme = "dark" if request.args.get("theme", "light") == "dark" else "light"
    if not manifest or "/" in manifest or "\\" in manifest or manifest.startswith(".") or ".." in manifest:
        return jsonify({"error": "非法文件名"}), 400
    mpath = os.path.join(REPORT_FOLDER, manifest)
    if not os.path.exists(mpath):
        return "帧数据不存在", 404
    try:
        with open(mpath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return "帧数据解析失败", 500
    rec = None
    for r in data.get("frames", []):
        if r.get("frame_idx") == frame:
            rec = r
            break
    if rec is None:
        return "未找到该帧数据", 404
    md = _build_video_frame_markdown(rec, data.get("source_name", "视频"))
    html_body = _md_to_html(md)
    head = (
        '<!DOCTYPE html><html lang="zh-CN" class="%s"><head><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>帧 #%d 裂隙报告</title><style>%s</style></head>' % (theme, frame, _report_css(theme, embed))
    )
    if embed:
        return head + '<body><div class="card">' + html_body + '</div></body></html>'
    return head + '<body><div class="wrap"><div class="card">' + html_body + '</div></body></html>'

@app.route("/api/detect", methods=["POST"])
def detect():
    if "file" not in request.files:
        return jsonify({"error": "未提供图片文件"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "未选择文件"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "不支持的文件格式，请上传 JPG/PNG/BMP/TIFF"}), 400
    filename = f"{uuid.uuid4().hex}.jpg"
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)
    img = imread_unicode(upload_path)
    if img is None:
        return jsonify({"error": "无法读取图片，请确认文件是否损坏"}), 400

    outcome = engine.run(img, image_path=upload_path)
    detections = outcome.detections
    cls = outcome.classification
    scene_dict = outcome.scene

    try:
        rec = make_history_record(file.filename, detections, outcome.num_separated_cracks, cls,
                                  outcome.report_url, outcome.summary_url,
                                  f"/results/{outcome.result_image}", "上传检测",
                                  original_image=f"/uploads/{filename}", scene=scene_dict)
        add_history_record(rec)
    except Exception as e:
        print(f"History record failed: {e}")

    ledger = record_ledger_batch(
        (request.form.get("site_id") or "").strip(), file.filename, detections, outcome, img,
        "上传检测", original_image=f"/uploads/{filename}",
    )

    return jsonify({"success":True,"num_detections":len(detections),"detections":detections,"total_separated_cracks":outcome.num_separated_cracks,"scale_mm_per_px":SCALE_MM_PER_PX,"result_image":f"/results/{outcome.result_image}","original_image":f"/uploads/{filename}","upload_path":upload_path,"category":cls["category"],"severity_score":cls["severity_score"],"classification_reason":cls["reason"],"scene":scene_dict,"report_url":outcome.report_url,"summary_url":outcome.summary_url,"ledger":ledger})

@app.route("/api/redetect", methods=["POST"])
def redetect():
    data = request.get_json(force=True)
    upload_path = data.get("upload_path", "")
    try:
        upload_path = resolve_upload_artifact(upload_path)
    except ValueError:
        return jsonify({"error": "图片文件路径无效或超出上传目录"}), 400
    if not os.path.exists(upload_path):
        return jsonify({"error": "图片文件路径无效或不存在"}), 400
    img = imread_unicode(upload_path)
    if img is None:
        return jsonify({"error": "无法读取图片"}), 400

    outcome = engine.run(img, image_path=upload_path)
    detections = outcome.detections
    cls = outcome.classification
    scene_dict = outcome.scene

    try:
        rec = make_history_record(os.path.basename(upload_path), detections, outcome.num_separated_cracks, cls,
                                  outcome.report_url, outcome.summary_url,
                                  f"/results/{outcome.result_image}", "重新检测",
                                  original_image=f"/uploads/{os.path.basename(upload_path)}", scene=scene_dict)
        add_history_record(rec)
    except Exception as e:
        print(f"History record failed on redetect: {e}")

    ledger = record_ledger_batch(
        (data.get("site_id") or "").strip(), os.path.basename(upload_path), detections, outcome, img,
        "重新检测", original_image=f"/uploads/{os.path.basename(upload_path)}",
    )

    return jsonify({"success":True,"num_detections":len(detections),"detections":detections,"total_separated_cracks":outcome.num_separated_cracks,"scale_mm_per_px":SCALE_MM_PER_PX,"result_image":f"/results/{outcome.result_image}","original_image":"","upload_path":upload_path,"category":cls["category"],"severity_score":cls["severity_score"],"classification_reason":cls["reason"],"scene":scene_dict,"report_url":outcome.report_url,"summary_url":outcome.summary_url,"ledger":ledger})


# ============================================================================
# S2-S5 可信性保障端点（专利技术交底书的具体实施，独立于现有检测主流程）
# ============================================================================

_trust_evaluator = TrustEvaluator()
_evidence_store = EvidenceStore(str(_BASE / "logs" / "trust_records"))
_C2_SAMPLES = max(1, int(os.environ.get("CRACKSIGHT_C2_SAMPLES", "1")))
_C2_SAMPLE_SEED = int(os.environ.get("CRACKSIGHT_C2_SAMPLE_SEED", "0"))


def _eval_trust_for_image(img, *, detection=None, semantic_reports=None,
                          image_md5="", image_path="", record_id="",
                          collect_c2=True, save_version=True, persist=True,
                          batch_stat_failed=False):
    """对一张图（或已有检测结果）跑 S1 输出 -> S2 -> S3 -> S4 -> S5。"""
    if detection is None:
        detection = engine.run(img, image_path=image_path or None,
                               want_report=False, want_scene=True, save_artifacts=False)

    dets = detection.detections if hasattr(detection, "detections") else detection.get("detections", [])
    scene_dict = getattr(detection, "scene", None) if hasattr(detection, "scene") else detection.get("scene")
    cls = getattr(detection, "classification", None) if hasattr(detection, "classification") else detection.get("classification")

    if semantic_reports is None and collect_c2 and auditor is not None and dets:
        try:
            from PIL import Image
            if isinstance(img, Image.Image):
                pil = img
            else:
                pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            collector = SemanticC2Collector(
                auditor, samples=_C2_SAMPLES, sample_seed=_C2_SAMPLE_SEED
            )
            semantic_reports = collector.collect_batch(dets, pil, samples=_C2_SAMPLES)
        except Exception as e:
            print(f"c2 collection failed (degrade to geometry-only): {e}")
            semantic_reports = []

    if not image_md5:
        image_md5 = __import__("hashlib").md5(img.tobytes()).hexdigest() if hasattr(img, "tobytes") else ""

    result = _trust_evaluator.evaluate(
        detections=dets,
        semantic_reports=semantic_reports,
        scene=scene_dict,
        classification=cls,
        image_md5=image_md5,
        image_path=image_path or "",
        record_id=record_id,
        batch_stat_failed=batch_stat_failed,
        save_version=save_version,
        scale_mm_per_px=SCALE_MM_PER_PX,
    )
    if persist:
        try:
            _evidence_store.save(result.to_dict())
        except Exception as e:
            print(f"证据链落盘失败（不影响评估结果）: {e}")
    return result, dets, scene_dict, cls


@app.route("/api/trust_eval", methods=["POST"])
def trust_eval():
    """对上传图像做完整可信性评估（S1->S5），返回 c1/c2/d/T/代价等级/四态路由/证据链。"""
    if "file" not in request.files:
        return jsonify({"error": "未提供图片文件"}), 400
    file = request.files["file"]
    if not allowed_file(file.filename):
        return jsonify({"error": "不支持的文件格式"}), 400
    raw = file.read()
    img = imread_unicode_bytes(raw)
    if img is None:
        return jsonify({"error": "无法读取图片"}), 400
    md5 = __import__("hashlib").md5(raw).hexdigest()
    try:
        result, dets, scene_dict, cls = _eval_trust_for_image(
            img, image_md5=md5, image_path=file.filename, save_version=True)
        return jsonify({"success": True, "trust": result.to_dict(),
                        "num_detections": len(dets)})
    except Exception as e:
        return jsonify({"error": f"可信性评估失败: {e}"}), 500


@app.route("/api/trust/eval_history", methods=["POST"])
def trust_eval_history():
    """对历史记录中的图像做事后可信性评估（不重新检测，仅用已存 detections 结构）。"""
    data = request.get_json(force=True)
    detections = data.get("detections")
    if not isinstance(detections, list):
        return jsonify({"error": "需要提供 detections 数组"}), 400
    md5 = data.get("image_md5", "")
    try:
        semantic = data.get("semantic_reports")
        result = _trust_evaluator.evaluate(
            detections=detections,
            semantic_reports=semantic,
            scene=data.get("scene"),
            classification=data.get("classification"),
            image_md5=md5,
            image_path=data.get("image_path", ""),
            batch_stat_failed=bool(data.get("batch_stat_failed", False)),
            scale_mm_per_px=float(data.get("scale_mm_per_px", SCALE_MM_PER_PX)),
        )
        _evidence_store.save(result.to_dict())
        return jsonify({"success": True, "trust": result.to_dict()})
    except Exception as e:
        return jsonify({"error": f"可信性评估失败: {e}"}), 500


@app.route("/api/trust/chain/<record_id>", methods=["GET"])
def trust_chain(record_id):
    """回放接口：返回指定 record_id 最近一次评估的证据链。"""
    try:
        ev = _evidence_store.load(record_id)
        return jsonify({"success": True, "record": ev})
    except FileNotFoundError:
        pass
    for rec in reversed(_trust_evaluator.version_chain.records):
        if rec.batch_id == record_id:
            return jsonify({"success": True, "version": rec.checksum,
                            "rollback_to": _trust_evaluator.version_chain.rollback_target()})
    return jsonify({"error": "未找到该记录的证据链"}), 404


@app.route("/api/trust/records", methods=["GET"])
def trust_records():
    """列出已落盘的可信性记录摘要（供复核与标定脚本使用）。"""
    limit = int(request.args.get("limit", "100"))
    records = _evidence_store.list_records()
    return jsonify({"success": True, "total": len(records), "records": records[-limit:]})


@app.route("/api/trust/review", methods=["POST"])
def trust_review():
    """人工复核动作入链：accept / modify / reject。"""
    data = request.get_json(force=True) or {}
    record_id = str(data.get("record_id") or "")
    if not record_id:
        return jsonify({"error": "需要提供 record_id"}), 400
    try:
        out = _evidence_store.apply_review(
            record_id=record_id,
            statement_index=int(data.get("statement_index", 0)),
            action=str(data.get("action") or ""),
            reviewer=str(data.get("reviewer") or ""),
            new_statement=data.get("new_statement"),
        )
        return jsonify({"success": True, **out})
    except (FileNotFoundError, ValueError, IndexError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"复核动作失败: {e}"}), 500


@app.route("/api/trust/batch_check", methods=["POST"])
def trust_batch_check():
    """批量统计结论汇总校验：失败时返回应冻结的指令。"""
    data = request.get_json(force=True) or {}
    records = data.get("records")
    if not isinstance(records, list):
        return jsonify({"error": "需要提供 records 数组"}), 400
    result = check_batch_connectivity(
        records,
        tolerance=float(data.get("tolerance", 0.25)),
        prior_range=data.get("prior_range"),
    )
    return jsonify({
        "success": True,
        "aggregate": result.to_dict(),
        "freeze_required": bool(result.failed),
    })


@app.route("/api/video/upload", methods=["POST"])
def video_upload():
    """接收视频文件上传，返回视频路径和基本信息"""
    if "file" not in request.files:
        return jsonify({"error": "未提供视频文件"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "未选择文件"}), 400
    if not allowed_video(file.filename):
        return jsonify({"error": "不支持的格式，请上传 MP4/AVI/MOV/MKV/WEBM"}), 400
    ext = os.path.splitext(file.filename)[1].lower()
    filename = f"{uuid.uuid4().hex}{ext}"
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)
    cap = cv2.VideoCapture(upload_path)
    if not cap.isOpened():
        os.remove(upload_path)
        return jsonify({"error": "无法读取视频文件"}), 400
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    cap.release()
    return jsonify({
        "success": True,
        "video_path": upload_path,
        "filename": filename,
        "fps": round(fps, 1),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration": round(duration, 1)
    })


@app.route("/api/video/stream", methods=["GET"])
def video_stream():
    """SSE 流式抽帧检测：逐帧读取视频并实时返回检测结果"""
    video_path = request.args.get("video_path", "")
    frame_interval = int(request.args.get("interval", "5"))
    conf = float(request.args.get("conf", "0.25"))

    try:
        video_path = resolve_upload_artifact(video_path)
    except ValueError:
        return jsonify({"error": "视频文件路径无效或超出上传目录"}), 400
    if not os.path.exists(video_path):
        return jsonify({"error": "视频文件路径无效或不存在"}), 400

    def generate():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            yield f"data: {json.dumps({'error': '无法打开视频文件'})}\n\n"
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        src_name = os.path.basename(video_path)
        session = MonitorSession("video", src_name, LOG_FOLDER, REPORT_FOLDER)
        log_path = session.open_log()

        frame_idx = 0
        processed = 0
        detected_frames = 0
        total_detections = 0
        fps_times = []
        frame_records = {}
        completed_normally = False
        _client_gone = False

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_interval != 0:
                    frame_idx += 1
                    continue

                t0 = time.time()
                result = engine.predict(frame, conf=conf, iou=0.5, imgsz=640)
                inference_time = time.time() - t0
                fps_times.append(1.0 / inference_time if inference_time > 0 else 0)

                num_det = len(result.boxes) if result.boxes is not None else 0
                confs = [float(b.conf[0].cpu().numpy()) for b in result.boxes] if num_det > 0 else []
                avg_conf = sum(confs) / len(confs) if confs else 0
                widths, lengths = [], []

                # 逐帧量测 + 严重度研判（与图片检测同口径）
                detections = []
                all_cracks = []
                if num_det > 0:
                    detected_frames += 1
                    total_detections += num_det
                    mask_arrays = engine.masks_to_numpy(result)
                    if mask_arrays:
                        for mask_data in mask_arrays[:num_det]:
                            try:
                                sep_result, meas = engine.separate_and_measure(mask_data)
                                cracks = []
                                for crack, m in zip(sep_result.separated_cracks, meas):
                                    cracks.append({
                                        "id": crack.id,
                                        "method": crack.method.value,
                                        "length_mm": round(m.length_mm, 2),
                                        "width_mm": round(m.width_mm, 2),
                                        "dip_angle_deg": round(m.dip_angle_deg, 1),
                                    })
                                    all_cracks.append(cracks[-1])
                                    widths.append(cracks[-1]["width_mm"])
                                    lengths.append(cracks[-1]["length_mm"])
                                detections.append({"separation": {"cracks": cracks}})
                            except Exception:
                                continue
                frame_cls = classify_detection(detections, len(all_cracks))

                annotated = result.plot()
                vf_url = ""
                if num_det > 0:
                    # 保存标注帧图，供右侧点击该帧回显报告
                    vf_name = f"vf_{uuid.uuid4().hex}.jpg"
                    cv2.imwrite(os.path.join(RESULT_FOLDER, vf_name), annotated)
                    vf_url = f"/results/{vf_name}"
                    frame_records[frame_idx] = {
                        "frame_idx": frame_idx,
                        "num_detections": num_det,
                        "category": frame_cls["category"],
                        "severity_score": round(frame_cls["severity_score"], 1),
                        "reason": frame_cls["reason"],
                        "cracks": all_cracks,
                        "image_url": vf_url,
                    }
                _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                b64 = base64.b64encode(buf).decode("ascii")

                try:
                    session.log_frame(frame_idx, num_det,
                                      confs[0] if num_det > 0 else 0,
                                      avg_conf if num_det > 0 else 0,
                                      widths, lengths)
                except Exception:
                    pass

                avg_fps = sum(fps_times) / len(fps_times) if fps_times else 0
                progress = round((frame_idx / total_frames) * 100, 1) if total_frames > 0 else 0

                payload = {
                    "frame_idx": frame_idx,
                    "processed": processed + 1,
                    "progress": progress,
                    "num_detections": num_det,
                    "avg_conf": round(avg_conf, 3) if num_det > 0 else 0,
                    "detected_frames": detected_frames,
                    "total_detections": total_detections,
                    "inference_ms": round(inference_time * 1000, 1),
                    "avg_fps": round(avg_fps, 1),
                    "total_frames": total_frames,
                    "category": frame_cls["category"],
                    "severity_score": frame_cls["severity_score"],
                    "log_path": os.path.basename(log_path),
                    "image": b64
                }
                yield f"data: {json.dumps(payload)}\n\n"

                processed += 1
                frame_idx += 1

                # No periodic torch.cuda.empty_cache() here: releasing the
                # caching allocator costs a device sync (~0.3 ms, measured) and
                # just makes the next frame re-request that memory, so it is a
                # small net loss on the frame loop.

            completed_normally = True
        except GeneratorExit:
            _client_gone = True
        finally:
            cap.release()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 无论正常完成还是被中断（客户端停止），都生成报告与逐帧 manifest
            report_url = None
            try:
                summary = session.finalize(reason="completed" if completed_normally else "stopped")
                md = session.build_report_markdown()
                report_url = session.save_report(md)
            except Exception as e:
                print(f"Monitor log/report generation failed: {e}")

            manifest_name = None
            try:
                if frame_records:
                    manifest_name = f"video_frames_{uuid.uuid4().hex}.json"
                    with open(os.path.join(REPORT_FOLDER, manifest_name), "w", encoding="utf-8") as f:
                        json.dump({"source_name": src_name, "frames": list(frame_records.values())},
                                  f, ensure_ascii=False)
            except Exception as e:
                print(f"Video frame manifest write failed: {e}")

            _video_last_report.clear()
            _video_last_report.update({"report_url": report_url, "frame_manifest": manifest_name})

            if completed_normally and not _client_gone:
                done = {
                    "done": True,
                    "total_processed": processed,
                    "detected_frames": detected_frames,
                    "total_detections": total_detections,
                    "avg_fps": round(sum(fps_times) / len(fps_times), 1) if fps_times else 0,
                    "total_frames": total_frames,
                    "fps": fps,
                    "report_url": report_url,
                    "frame_manifest": manifest_name
                }
                try:
                    yield f"data: {json.dumps(done)}\n\n"
                except GeneratorExit:
                    pass

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# 最近一次视频检测的报告结果（停止后可查询）
_video_last_report = {}

@app.route("/api/video/status")
def video_status():
    """返回最近一次视频检测生成的报告 URL 与逐帧 manifest（含中途停止的情况）。"""
    if _video_last_report.get("report_url"):
        return jsonify({
            "available": True,
            "report_url": _video_last_report["report_url"],
            "frame_manifest": _video_last_report.get("frame_manifest") or ""
        })
    return jsonify({"available": False})

# ---- 全局摄像头管理 ----
_camera_caps = {}
_camera_locks = {}
import threading
_cam_lock = threading.Lock()

def _get_camera_stream(camera_id, width, height):
    """获取或创建共享的 VideoCapture，避免多线程重复打开同一摄像头"""
    with _cam_lock:
        key = f"cam_{camera_id}"
        if key not in _camera_caps:
            cap = cv2.VideoCapture(camera_id)
            if not cap.isOpened():
                return None
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            _camera_caps[key] = cap
            _camera_locks[key] = threading.Lock()
        return _camera_caps[key], _camera_locks[key]

@app.route("/api/camera/stream", methods=["GET"])
def camera_stream():
    """SSE 流式摄像头实时检测：从摄像头读取帧并实时返回检测结果"""
    camera_id = int(request.args.get("camera_id", "0"))
    conf = float(request.args.get("conf", "0.25"))
    frame_interval = int(request.args.get("interval", "2"))

    def generate():
        cap, lock = _get_camera_stream(camera_id, None, None) or (None, None)
        if cap is None:
            yield f"data: {json.dumps({'error': '无法打开摄像头 %d' % camera_id})}\n\n"
            return

        session = MonitorSession("camera", f"camera_{camera_id}", LOG_FOLDER, REPORT_FOLDER)
        log_path = session.open_log()

        frame_idx = 0
        processed = 0
        detected_frames = 0
        total_detections = 0
        fps_times = []
        running = True
        interrupted = True
        _client_gone = False

        try:
            while running:
                with lock:
                    ret, frame = cap.read()
                if not ret:
                    # 摄像头断开，尝试重新打开
                    yield f"data: {json.dumps({'error': '摄像头读取失败，请检查连接'})}\n\n"
                    break
                interrupted = False

                if frame_idx % frame_interval != 0:
                    frame_idx += 1
                    continue

                t0 = time.time()
                result = engine.predict(frame, conf=conf, iou=0.5, imgsz=640)
                inference_time = time.time() - t0
                fps_times.append(1.0 / inference_time if inference_time > 0 else 0)

                num_det = len(result.boxes) if result.boxes is not None else 0
                widths, lengths = [], []
                if num_det > 0:
                    detected_frames += 1
                    total_detections += num_det
                    confs = [float(b.conf[0].cpu().numpy()) for b in result.boxes]
                    avg_conf = sum(confs) / len(confs) if confs else 0
                    mask_arrays = engine.masks_to_numpy(result)
                    if mask_arrays:
                        for mask_data in mask_arrays[:num_det]:
                            try:
                                _, meas = engine.separate_and_measure(mask_data)
                                for m in meas:
                                    widths.append(round(m.width_mm, 2))
                                    lengths.append(round(m.length_mm, 2))
                            except Exception:
                                continue

                annotated = result.plot()
                _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
                b64 = base64.b64encode(buf).decode("ascii")

                try:
                    session.log_frame(frame_idx, num_det,
                                      confs[0] if num_det > 0 else 0,
                                      avg_conf if num_det > 0 else 0,
                                      widths, lengths)
                except Exception:
                    pass

                avg_fps = sum(fps_times) / len(fps_times) if fps_times else 0
                if len(fps_times) > 60:
                    fps_times = fps_times[-60:]

                payload = {
                    "frame_idx": frame_idx,
                    "processed": processed + 1,
                    "num_detections": num_det,
                    "avg_conf": round(avg_conf, 3) if num_det > 0 else 0,
                    "detected_frames": detected_frames,
                    "total_detections": total_detections,
                    "inference_ms": round(inference_time * 1000, 1),
                    "avg_fps": round(avg_fps, 1),
                    "log_path": os.path.basename(log_path),
                    "image": b64
                }
                yield f"data: {json.dumps(payload)}\n\n"

                processed += 1
                frame_idx += 1

                # (No periodic empty_cache: see the note in the video stream.)
        except GeneratorExit:
            _client_gone = True
        finally:
            report_url = None
            try:
                summary = session.finalize(reason="stopped")
                md = session.build_report_markdown()
                report_url = session.save_report(md)
            except Exception as e:
                print(f"Camera monitor report generation failed: {e}")
            if not interrupted and not _client_gone:
                stop = {
                    "done": True,
                    "total_processed": processed,
                    "detected_frames": detected_frames,
                    "total_detections": total_detections,
                    "avg_fps": round(sum(fps_times) / len(fps_times), 1) if fps_times else 0,
                    "report_url": report_url
                }
                try:
                    yield f"data: {json.dumps(stop)}\n\n"
                except GeneratorExit:
                    pass

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/api/camera/stop", methods=["POST"])
def camera_stop():
    """关闭摄像头"""
    camera_id = int(request.json.get("camera_id", 0))
    key = f"cam_{camera_id}"
    with _cam_lock:
        if key in _camera_caps:
            _camera_caps[key].release()
            del _camera_caps[key]
            if key in _camera_locks:
                del _camera_locks[key]
    return jsonify({"success": True})

@app.route("/api/monitor/logs")
def monitor_logs():
    """列出最近的历史监控日志摘要"""
    limit = int(request.args.get("limit", "50"))
    source_type = request.args.get("source_type", "").strip()
    sessions = list_monitor_sessions(LOG_FOLDER, limit=limit)
    if source_type:
        sessions = [s for s in sessions if s.get("source_type") == source_type]
    return jsonify({"success": True, "sessions": sessions})

@app.route("/api/monitor/logs/<filename>")
def monitor_log_detail(filename):
    """读取某个监控日志文件的内容"""
    if "/" in filename or "\\" in filename or filename.endswith(".."):
        return jsonify({"error": "非法文件名"}), 400
    filepath = os.path.join(LOG_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "日志文件不存在"}), 404
    entries = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except Exception:
                continue
    return jsonify({"success": True, "filename": filename, "entries": entries})

if __name__ == "__main__":
    # 注意：0.0.0.0 是“监听本机所有网卡”的绑定地址，不是浏览器访问地址。
    # 浏览器请访问 http://127.0.0.1:5001/ ；同一局域网内的手机/平板可用本机局域网 IP。
    print("Server starting, browse at http://127.0.0.1:5001/  (bound to 0.0.0.0:5001, i.e. all local interfaces)")
    print(f"  Device: {device}")
    vlm_st = "Qwen3-VL-2B 已就绪" if auditor is not None else "未加载 VLM"
    print(f"  VLM: {vlm_st}")
    print(f"  Scale: {SCALE_MM_PER_PX} mm/px")
    # host="0.0.0.0"：同时允许本机与局域网访问；若只想本机访问可改为 "127.0.0.1"
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)
