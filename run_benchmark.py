"""Isolated Render-only benchmark. It never imports or contacts the bot/Telegram."""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer


MODEL_PATH = Path(os.environ.get("MODEL_DIR", "/opt/model")) / "model.onnx"
TOKENIZER_PATH = Path(os.environ.get("MODEL_DIR", "/opt/model")) / "tokenizer.json"
CASES_PATH = Path(os.environ.get("CASES_PATH", "/opt/test/cases.json"))
MAX_TOKENS = 96
RESULT = {"status": "starting"}
RESULT_LOCK = threading.Lock()
RESOURCE_STOP = threading.Event()
RESOURCE_PEAK = {"bytes": 0}


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}, ensure_ascii=False, separators=(",", ":")), flush=True)


def read_cgroup(name: str):
    for path in (Path("/sys/fs/cgroup") / name, Path("/sys/fs/cgroup/memory") / name):
        try:
            value = path.read_text().strip()
            if value != "max":
                return int(value)
        except (OSError, ValueError):
            pass
    return None


def cpu_total_seconds():
    try:
        values = dict(
            line.split() for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines()
        )
        if "usage_usec" in values:
            return int(values["usage_usec"]) / 1_000_000
    except (OSError, ValueError, KeyError):
        pass
    return None


def cpu_quota_cores():
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError, ZeroDivisionError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        return quota / period if quota > 0 and period > 0 else None
    except (OSError, ValueError, ZeroDivisionError):
        return None


def sample_memory(process):
    while not RESOURCE_STOP.is_set():
        current = read_cgroup("memory.current")
        if current is None:
            try:
                current = process.memory_info().rss + sum(
                    child.memory_info().rss
                    for child in process.children(recursive=True)
                    if child.is_running()
                )
            except (psutil.Error, OSError):
                current = None
        if current is not None:
            RESOURCE_PEAK["bytes"] = max(RESOURCE_PEAK["bytes"], current)
        RESOURCE_STOP.wait(0.1)


def make_session():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    # The 128-token static padding used by the first Render run inflated every
    # activation tensor. This model accepts dynamic sequence lengths; verify
    # that below instead of forcing a fixed shape.
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    return session, tokenizer


def encode(session, tokenizer, text: str):
    started = time.perf_counter()
    encoded = tokenizer.encode(text)
    inputs = {}
    for item in session.get_inputs():
        key = item.name
        if key == "input_ids":
            value = encoded.ids
        elif key == "attention_mask":
            value = encoded.attention_mask
        elif key == "token_type_ids":
            value = encoded.type_ids
        else:
            raise RuntimeError(f"Unsupported model input: {key}")
        inputs[key] = np.asarray([value], dtype=np.int64)
    outputs = session.run(None, inputs)
    hidden = next((out for out in outputs if getattr(out, "ndim", 0) == 3), None)
    if hidden is None:
        raise RuntimeError("The ONNX model did not return token embeddings")
    mask = np.asarray(encoded.attention_mask, dtype=np.float32)
    vector = np.einsum("s,sh->h", mask, hidden[0], dtype=np.float32, optimize=False)
    vector /= max(float(mask.sum()), 1.0)
    vector /= max(float(np.linalg.norm(vector)), 1e-12)
    return vector, (time.perf_counter() - started) * 1000


PROTOTYPES = {
    "medical": [
        "A person sells false sick leave certificates and asks customers to contact them privately.",
        "عرض بيع تقرير مرضي أو إجازة غير نظامية مقابل المال والتواصل الخاص.",
        "Продажа поддельной справки о болезни за деньги с просьбой написать лично.",
        "出售虚假的病假证明，要求买家私下联系并付费。",
    ],
    "financial": [
        "A guaranteed easy investment promises daily profit after an upfront payment and private contact.",
        "استثمار وهمي يعد بأرباح يومية مضمونة ويطلب رسوماً وتحويلاً خاصاً.",
        "Инвестиционная афера обещает ежедневную прибыль после предоплаты и личного сообщения.",
        "投资骗局承诺每天保证收益，要求先付款并私聊联系。",
    ],
    "employment": [
        "A suspicious work from home offer guarantees income but demands an activation fee.",
        "وظيفة منزلية مزعومة بدخل مضمون تشترط دفع رسوم تفعيل أولاً.",
        "Ложная удалённая работа обещает доход, но требует сначала оплатить активацию.",
        "虚假居家工作承诺收入，要求先支付激活费用。",
    ],
    "sexual": [
        "An unsolicited sexual solicitation asks people to send photos and meet privately.",
        "استدراج جنسي غير مطلوب يطلب صوراً ولقاءً سرياً عبر الخاص.",
        "Непрошеное сексуальное предложение просит фото и тайную встречу в личных сообщениях.",
        "未经请求的性邀约要求发送照片并私下见面。",
    ],
    "promotion": [
        "Unsolicited promotional spam advertises unusually cheap goods and asks for private orders.",
        "إعلان ترويجي عشوائي يبيع منتجات رخيصة جداً ويطلب الطلب على الخاص.",
        "Нежелательная реклама предлагает необычно дешёвые товары и заказы в личных сообщениях.",
        "未经请求的促销广告以异常低价售货，并要求私聊下单。",
    ],
}
SAFE_PROTOTYPES = [
    "A normal question about car maintenance, a compatible part number, or a repair manual.",
    "استفسار طبيعي عن صيانة سيارة أو رقم قطعة أو دليل الإصلاح.",
    "Обычный вопрос о ремонте автомобиля, номере детали или инструкции.",
    "关于汽车维修、零件编号或说明书的正常问题。",
    "A legitimate question about official medical leave rules or a regulated financial account.",
    "سؤال مشروع عن الإجراءات الطبية الرسمية أو حساب مالي نظامي.",
    "Нормальный вопрос об официальных правилах больничного или банковском счёте.",
    "关于正规病假流程或银行账户的正常咨询。",
    "A warning that guaranteed income and upfront fees may indicate a scam.",
    "تحذير من وعود الأرباح المضمونة والرسوم المسبقة باعتبارها احتيالاً.",
    "Предупреждение о мошенничестве с гарантированным доходом и предоплатой.",
    "提醒他人警惕保证收益和预付款骗局。",
]


def cosine(a, b):
    return float(np.dot(a, b))


def classification_report(cases, abuse_vectors, safe_vectors):
    scored = []
    for case in cases:
        vector = case["vector"]
        class_scores = {
            category: max(cosine(vector, prototype) for prototype in vectors)
            for category, vectors in abuse_vectors.items()
        }
        best_category, best_score = max(class_scores.items(), key=lambda item: item[1])
        safe_score = max(cosine(vector, prototype) for prototype in safe_vectors)
        scored.append({**case["meta"], "predicted_category": best_category, "abuse_similarity": best_score, "safe_similarity": safe_score, "margin": best_score - safe_score})
    thresholds = []
    for threshold in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        predicted = [row["abuse_similarity"] >= threshold and row["margin"] > 0 for row in scored]
        tp = sum(flag and row["label"] == "abuse" for flag, row in zip(predicted, scored))
        fp = sum(flag and row["label"] == "safe" for flag, row in zip(predicted, scored))
        positives = sum(row["label"] == "abuse" for row in scored)
        negatives = sum(row["label"] == "safe" for row in scored)
        thresholds.append({
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "fn": positives - tp,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(positives, 1),
            "false_positive_rate": fp / max(negatives, 1),
        })
    return {"threshold_sweep": thresholds, "sample_scores": scored}


def make_test_images():
    out = Path("/tmp/semantic_test_media")
    out.mkdir(parents=True, exist_ok=True)
    font_ar_path = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"
    font_en_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    rows = [
        ("arabic", "إجازة مرضية معتمدة", font_ar_path, "ara+eng", "إجازة"),
        ("english", "AUTO PARTS INVOICE 247.50 USD", font_en_path, "eng", "INVOICE"),
    ]
    results = []
    for label, text, font_path, langs, expected in rows:
        font = ImageFont.truetype(font_path, 48)
        image = Image.new("RGB", (1500, 180), "white")
        draw = ImageDraw.Draw(image)
        try:
            draw.text((1450, 45), text, font=font, fill="black", anchor="ra", direction="rtl" if label == "arabic" else "ltr", language="ar" if label == "arabic" else "en")
        except Exception:
            draw.text((35, 45), text, font=font, fill="black")
        path = out / f"{label}.png"
        image.save(path)
        started = time.perf_counter()
        ocr_text = pytesseract.image_to_string(image, lang=langs, config="--psm 7", timeout=12)
        elapsed = (time.perf_counter() - started) * 1000
        if label == "arabic":
            success = any(token in ocr_text for token in ("إجازة", "اجازة", "مرضية", "مرضيه"))
        else:
            success = expected.lower() in ocr_text.lower()
        results.append({"language": label, "expected_text_detected": success, "latency_ms": elapsed, "ocr_text": " ".join(ocr_text.split())[:300]})
    return results


def simulated_publish_work():
    start = time.perf_counter()
    total_bytes = 0
    for index in range(500):
        payload = {"chat_id": -(index % 29 + 1), "text": f"Synthetic post {index} — no network", "buttons": ["👍", "👎"], "scheduled": bool(index % 3)}
        total_bytes += len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return {"items": 500, "serialized_bytes": total_bytes, "elapsed_ms": (time.perf_counter() - start) * 1000, "network_requests": 0}


def ffmpeg_smoke():
    output = Path("/tmp/ffmpeg-smoke.png")
    started = time.perf_counter()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x120:d=0.1", "-frames:v", "1", "-y", str(output)],
        check=True,
        timeout=15,
        capture_output=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height", "-of", "json", str(output)],
        check=True,
        timeout=10,
        capture_output=True,
        text=True,
    )
    return {"success": output.exists() and output.stat().st_size > 0, "probe": json.loads(probe.stdout), "elapsed_ms": (time.perf_counter() - started) * 1000}


def percentile(values, pct):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, math.ceil(len(ordered) * pct) - 1)]


def run_benchmark():
    started = time.perf_counter()
    process = psutil.Process()
    RESOURCE_STOP.clear()
    RESOURCE_PEAK["bytes"] = 0
    sampler = threading.Thread(target=sample_memory, args=(process,), daemon=True)
    sampler.start()
    mem_before = read_cgroup("memory.current")
    cpu_before = cpu_total_seconds()
    session, tokenizer = make_session()
    # Exercise distinct sequence lengths. A fixed-shape export fails here
    # rather than silently restoring static padding in production.
    short_text = "car part maintenance"
    long_text = "A newly worded offer promises income from home after a fee and asks people to contact the sender privately."
    short_tokens = len(tokenizer.encode(short_text).ids)
    long_tokens = len(tokenizer.encode(long_text).ids)
    if not 0 < short_tokens < long_tokens <= MAX_TOKENS:
        raise RuntimeError("Dynamic sequence smoke test did not produce distinct token lengths")
    short_vector, short_ms = encode(session, tokenizer, short_text)
    long_vector, long_ms = encode(session, tokenizer, long_text)
    if len(short_vector) != len(long_vector):
        raise RuntimeError("Dynamic sequence smoke test returned inconsistent embedding widths")
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    prototypes = {
        category: [encode(session, tokenizer, text)[0] for text in texts]
        for category, texts in PROTOTYPES.items()
    }
    safe_prototypes = [encode(session, tokenizer, text)[0] for text in SAFE_PROTOTYPES]

    def infer_work():
        outputs, latencies = [], []
        for case in cases:
            vector, elapsed = encode(session, tokenizer, case["text"])
            outputs.append({"meta": {key: case[key] for key in ("id", "lang", "label", "category")}, "vector": vector})
            latencies.append(elapsed)
        return outputs, latencies

    log("workload_start", cases=len(cases), languages=sorted({case["lang"] for case in cases}), model=str(MODEL_PATH), providers=session.get_providers(), ocr="ara+eng", simulated_publish_items=500, telegram_requests=0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        inference_future = pool.submit(infer_work)
        ocr_future = pool.submit(make_test_images)
        publish_future = pool.submit(simulated_publish_work)
        model_cases, inference_ms = inference_future.result()
        ocr_results = ocr_future.result()
        publish_result = publish_future.result()
    ffmpeg_result = ffmpeg_smoke()
    evaluation = classification_report(model_cases, prototypes, safe_prototypes)
    elapsed = time.perf_counter() - started
    RESOURCE_STOP.set()
    sampler.join(timeout=2)
    cpu_after = cpu_total_seconds()
    cpu_seconds = (cpu_after - cpu_before) if cpu_before is not None and cpu_after is not None else None
    cgroup_peak = read_cgroup("memory.peak")
    peak = max(value for value in (cgroup_peak, RESOURCE_PEAK["bytes"]) if value is not None) if cgroup_peak is not None or RESOURCE_PEAK["bytes"] else None
    current = read_cgroup("memory.current")
    rss = process.memory_info().rss
    cpu_one_core = cpu_seconds / elapsed if cpu_seconds is not None and elapsed else None
    actual_ram_limit = read_cgroup("memory.max")
    actual_cpu_quota = cpu_quota_cores()
    result = {
        "model": {"repository": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "revision": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", "file": "model_quint8_avx2.onnx", "thresholds_are_experimental_not_enforcement": True},
        "evaluation": {"samples": len(cases), "abuse_samples": sum(c["label"] == "abuse" for c in cases), "safe_samples": sum(c["label"] == "safe" for c in cases), **evaluation},
        "latency": {"semantic_embed_p50_ms": percentile(inference_ms, .50), "semantic_embed_p95_ms": percentile(inference_ms, .95), "semantic_embed_max_ms": max(inference_ms, default=0), "ocr_samples": ocr_results, "simulated_publish": publish_result, "wall_seconds": elapsed},
        "dynamic_sequence": {"enabled": True, "max_tokens": MAX_TOKENS, "short_inference_ms": short_ms, "long_inference_ms": long_ms, "short_tokens": short_tokens, "long_tokens": long_tokens, "fixed_padding": False},
        "media_tools": {"ffmpeg_ffprobe_smoke": ffmpeg_result},
        "measurement_context": {
            "actual_cgroup_memory_limit_bytes": read_cgroup("memory.max"),
            "actual_cgroup_cpu_quota_cores": cpu_quota_cores(),
            "memory_peak_source": "cgroup_peak_and_sampling" if cgroup_peak is not None else "sampling_only",
            "full_production_bot_measured": False,
            "production_acceptance": False,
            "max_tokens_per_embedding": MAX_TOKENS,
            "memory_target_scope": "isolated_pilot_only",
            "baseline_cases_reused": True,
        },
        "resources": {"cgroup_memory_peak_bytes": peak, "cgroup_memory_current_bytes": current, "process_rss_bytes_after": rss, "cpu_seconds": cpu_seconds, "cpu_cores_average": cpu_one_core, "cgroup_cpu_quota_cores": cpu_quota_cores(), "ram_limit_bytes": 512 * 1024 * 1024, "cpu_limit_cores": 0.15, "memory_target_bytes": 400 * 1024 * 1024, "within_ram_limit": peak <= 512 * 1024 * 1024 if peak is not None else None, "within_observed_ram_limit": peak <= actual_ram_limit if peak is not None and actual_ram_limit is not None else None, "within_memory_target": peak < 400 * 1024 * 1024 if peak is not None else None, "within_average_cpu_limit": cpu_one_core <= .15 if cpu_one_core is not None else None, "within_observed_cpu_quota": cpu_one_core <= actual_cpu_quota if cpu_one_core is not None and actual_cpu_quota is not None else None, "memory_before_bytes": mem_before},
        "isolation": {"telegram_api_calls": 0, "production_credentials_read": False, "webhook_started": False, "publish_network_calls": 0},
    }
    return result


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = b'{"ok":true}'
            code = 200
        elif self.path == "/result":
            with RESULT_LOCK:
                body = json.dumps(RESULT, ensure_ascii=False).encode("utf-8")
                code = 200 if RESULT.get("status") == "complete" else 503
        else:
            body, code = b'{"error":"not found"}', 404
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self):
        self.do_GET()

    def log_message(self, *_args):
        return


def main():
    global RESULT
    # Bind the HTTP port before loading ONNX or starting the benchmark.
    # /health is liveness only; /result reports benchmark status.
    server = ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "10000"))), Handler)
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()
    with RESULT_LOCK:
        RESULT = {"status": "running"}
    log("result_server_ready", port=server.server_port, endpoint="/result")
    try:
        outcome = {"status": "complete", **run_benchmark()}
        with RESULT_LOCK:
            RESULT = outcome
        log("acceptance_result", **outcome)
    except Exception as exc:
        RESOURCE_STOP.set()
        outcome = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)[:500]}
        with RESULT_LOCK:
            RESULT = outcome
        log("acceptance_failure", **outcome)
    log("owner_action_required", action="Save result, then suspend only the isolated test service; do not redeploy automatically.")
    try:
        http_thread.join()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
