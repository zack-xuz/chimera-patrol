"""录制 Chimera Patrol 演示视频（Playwright 驱动 Chromium，ffmpeg 后期）。

用法（项目 venv，需已安装 playwright 与 pillow）：
    python scripts/record_demo.py                 # 启动 --demo、录制、生成 mp4
    python scripts/record_demo.py --postprocess-only   # 仅用已有录屏与打点重新剪辑

流程：
1. 检查 8000 端口空闲，启动 ``python -m chimera_patrol --demo``，等待健康检查与两路 Camera 在线。
2. 以 1920x1080 视口打开巡检台并开启录屏。各步骤等待真实结果（轮询 REST 接口或读取 DOM），
   不用固定秒数死等。每个步骤的起止时间写入 ``scripts/demo_out/marks.json``。
3. 录制结束后关闭服务进程树。
4. 后期：按打点保留"展示段"全长、"等待段"仅保留结尾 WAIT_TAIL_S 秒，前后各加一张纯色字卡，
   用 ffmpeg 输出 H.264 mp4。

步骤 ④（SOP 检查）不在本脚本中：闸门探针未通过，SOP 镜头已砍掉。
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "scripts" / "demo_out"
RAW_DIR = OUT / "raw"
MARKS_PATH = OUT / "marks.json"
SERVER_LOG = OUT / "server.log"
CARD_TITLE_PNG = OUT / "card_title.png"
CARD_END_PNG = OUT / "card_end.png"
FINAL_MP4 = OUT / "demo_v1.mp4"
SOP_MARKS = OUT / "marks_sop.json"
SOP_CLIP = OUT / "sop_clip.mp4"
SOP_OUT = OUT / "demo_v2.mp4"

BASE = "http://127.0.0.1:8000"
PORT = 8000
VIEWPORT = {"width": 1920, "height": 1080}
FPS = 25

# 展示停留（画面展示时间，不是等待结果）。
PANORAMA_DWELL_S = 6.0
DETAIL_DWELL_S = 8.0
INTRUSION_DWELL_S = 5.0
PAUSE_DWELL_S = 3.0
STATS_DWELL_S = 8.0
SOP_DWELL_S = 8.0

WAIT_TAIL_S = 3.0  # 等待段在成片中只保留结尾这么多秒（即触发状态变化的那一刻）
CARD_S = 4.0
CARD_TITLE = "Chimera Patrol"
CARD_LINE = "传统 CV 负责不过漏，VLM 负责不误报"
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
FONT_REG = Path(r"C:\Windows\Fonts\msyh.ttc")
FFMPEG_FALLBACK = Path(r"E:\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe")

CAM_FP = "false_positive"
CAM_INTRUSION = "intrusion_real"


# --------------------------------------------------------------------------- 工具


def ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    if FFMPEG_FALLBACK.exists():
        return str(FFMPEG_FALLBACK)
    raise RuntimeError("ffmpeg not found on PATH or at the fallback location")


def ffprobe_bin() -> str:
    return str(Path(ffmpeg_bin()).with_name("ffprobe.exe"))


def http_json(path: str) -> Any:
    with urllib.request.urlopen(BASE + path, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def port_in_use() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=1):
            return True
    except OSError:
        return False


def wait_until(fn: Callable[[], Any], timeout_s: float, what: str, interval: float = 1.0) -> Any:
    """轮询 fn 直到返回真值。接口暂时不可用时继续重试，超时抛出 TimeoutError。"""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            value = fn()
        except (OSError, json.JSONDecodeError):
            value = None
        if value:
            return value
        if time.monotonic() > deadline:
            raise TimeoutError(f"timeout after {timeout_s:.0f}s waiting for: {what}")
        time.sleep(interval)


def wait_until_dom(
    page: Any,
    js: str,
    pred: Callable[[Any], Any],
    timeout_s: float,
    what: str,
    interval: float = 0.5,
) -> Any:
    """在页面中求值 js，将结果交给 pred，直到 pred 返回真值。"""
    deadline = time.monotonic() + timeout_s
    while True:
        value = pred(page.evaluate(js))
        if value:
            return value
        if time.monotonic() > deadline:
            raise TimeoutError(f"timeout after {timeout_s:.0f}s waiting for: {what}")
        time.sleep(interval)


def first_event(query: str) -> dict[str, Any] | None:
    data = http_json(f"/api/events?{query}&limit=1")
    if data["total"] > 0:
        return data["items"][0]
    return None


def camera_state(camera_id: str) -> dict[str, Any] | None:
    for item in http_json("/api/cameras")["items"]:
        if item["id"] == camera_id:
            return item
    return None


def event_summary(event: dict[str, Any]) -> dict[str, Any]:
    vlm = event.get("vlm") or {}
    return {
        "event_id": event["id"],
        "camera_id": event["camera_id"],
        "event_type": event["event_type"],
        "status": event["status"],
        "created_ms": event["created_ms"],
        "vlm_verdict": vlm.get("verdict"),
        "vlm_confidence": vlm.get("confidence"),
        "vlm_description": vlm.get("description"),
    }


# --------------------------------------------------------------------- 服务进程


def start_server() -> subprocess.Popen[bytes]:
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(SERVER_LOG, "w", encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, "-m", "chimera_patrol", "--demo"],
        cwd=str(ROOT),
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    """Windows 下 venv 的 python 会派生子进程，必须按进程树结束。"""
    if proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    if port_in_use():
        raise RuntimeError(f"port {PORT} still in use after stopping the demo server")


def wait_server_ready(proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> None:
    def healthy() -> bool:
        if proc.poll() is not None:
            raise RuntimeError(f"demo server exited with code {proc.returncode}, see {SERVER_LOG}")
        return http_json("/api/health").get("status") == "ok"

    wait_until(healthy, timeout_s, "server health")

    def both_online() -> bool:
        cams = {c["id"]: c for c in http_json("/api/cameras")["items"]}
        return all(cams.get(cid, {}).get("status") == "online" for cid in (CAM_FP, CAM_INTRUSION))

    wait_until(both_online, timeout_s, "both cameras online")


# ----------------------------------------------------------------------- 打点


class Timeline:
    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.segments: list[dict[str, Any]] = []

    def now(self) -> float:
        return time.monotonic() - self.t0

    @contextmanager
    def segment(self, name: str, kind: str, note: str) -> Iterator[dict[str, Any]]:
        """kind 为 show（展示，全长保留）或 wait（等待，成片只保留结尾）。"""
        seg: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "note": note,
            "start_s": round(self.now(), 2),
            "end_s": None,
            "observed": {},
        }
        self.segments.append(seg)
        try:
            yield seg
        finally:
            seg["end_s"] = round(self.now(), 2)


# -------------------------------------------------------------------- 录制


def record(step_timeout_s: float) -> tuple[Path, list[dict[str, Any]]]:
    from playwright.sync_api import sync_playwright

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(
            viewport=VIEWPORT,
            record_video_dir=str(RAW_DIR),
            record_video_size=VIEWPORT,
        )
        page = ctx.new_page()
        tl = Timeline(time.monotonic())
        try:
            _run_steps(page, tl, step_timeout_s)
        finally:
            ctx.close()  # 关闭上下文后录屏文件才完整写出
            video_path = Path(page.video.path()) if page.video else None
            browser.close()
    if video_path is None or not video_path.exists():
        raise RuntimeError("playwright did not produce a video file")
    return video_path, tl.segments


def _run_steps(page: Any, tl: Timeline, step_timeout_s: float) -> None:
    timeout_ms = step_timeout_s * 1000

    # 0. 载入巡检台，等待两路画面真正出图（MJPEG 首帧）。
    with tl.segment("load_wall", "wait", "打开巡检台，等待两路画面出图"):
        page.goto(BASE + "/", wait_until="domcontentloaded")
        page.wait_for_selector(f'article.cam-card[data-camera-id="{CAM_FP}"] img.stream')
        page.wait_for_function(
            "() => { const imgs = [...document.querySelectorAll('img.stream')];"
            " return imgs.length === 2 && imgs.every(i => i.naturalWidth > 0); }",
            timeout=timeout_ms,
        )

    # ① 巡检台全景停留。
    with tl.segment("panorama", "show", "巡检台全景：两路实时画面与事件流") as seg:
        seg["observed"]["cards"] = page.locator("article.cam-card").count()
        time.sleep(PANORAMA_DWELL_S)

    # ② false_positive 路烟火事件被 VLM 拦截，进入详情页看描述。
    with tl.segment("wait_fp_smoke_dismissed", "wait", "等待 false_positive 路烟火事件变为已拦截") as seg:
        ev = wait_until(
            lambda: first_event(f"camera_id={CAM_FP}&event_type=smoke_fire&status=dismissed"),
            step_timeout_s,
            "false_positive smoke_fire event dismissed",
        )
        seg["observed"] = event_summary(ev)
    ev_id = ev["id"]
    desc = ev.get("vlm", {}).get("description") or http_json(f"/api/events/{ev_id}")["vlm"]["description"]

    with tl.segment("open_fp_detail", "show", "列表筛选后打开详情，展示 VLM 描述") as seg:
        page.select_option("#filter-camera", CAM_FP)
        page.select_option("#filter-type", "smoke_fire")
        page.select_option("#filter-status", "dismissed")
        row = f'.event-row[data-event-id="{ev_id}"]'
        page.wait_for_selector(row, timeout=timeout_ms)
        page.locator(row).scroll_into_view_if_needed()
        time.sleep(1.5)
        page.click(f'{row} a.event-link')
        page.wait_for_url(lambda url: "event.html" in url and ev_id in url, timeout=timeout_ms)
        page.get_by_text(desc, exact=False).first.wait_for(state="visible", timeout=timeout_ms)
        seg["observed"] = {"event_id": ev_id, "vlm_description_on_page": desc}
        time.sleep(DETAIL_DWELL_S)

    # ③ 样例闯入通道的事件被驳回，事件流徽章变化。
    page.goto(BASE + "/", wait_until="domcontentloaded")
    page.wait_for_selector("#event-list")
    page.select_option("#filter-camera", CAM_INTRUSION)
    # 先等列表里出现一条新的复核中事件（wait），再保留它从复核中翻转为已拦截的全过程（show）。
    # 已存在的已拦截行不算数，否则会错过徽章变化。
    rows_js = (
        "() => [...document.querySelectorAll('#event-list .event-row')].map(r => ({"
        " id: r.dataset.eventId, status: (r.querySelector('.badge[class*=\"st-\"]') || {className: ''}).className }))"
    )
    with tl.segment("wait_intrusion_pending", "wait", "等待 intrusion_real 路出现一条复核中事件") as seg:
        target = wait_until_dom(
            page,
            rows_js,
            lambda rows: next((r["id"] for r in rows if "st-pending_review" in r["status"]), None),
            step_timeout_s,
            "intrusion_real pending event in list",
            interval=0.3,
        )
        seg["observed"] = {"event_id": target}

    with tl.segment("show_intrusion_flip", "show", "事件流徽章：复核中 → 已拦截") as seg:
        row = f'.event-row[data-event-id="{target}"]'
        page.locator(row).scroll_into_view_if_needed()
        seen_pending_at = round(tl.now(), 2)
        final = wait_until_dom(
            page,
            rows_js,
            lambda rows: next(
                (r["status"] for r in rows if r["id"] == target and "st-pending_review" not in r["status"]),
                None,
            ),
            step_timeout_s,
            "target event leaves pending_review",
            interval=0.3,
        )
        seg["observed"] = {
            "event_id": target,
            "pending_shown_at_s": seen_pending_at,
            "final_badge_class": final,
            "final_badge_text": page.inner_text(f"{row} .badge[class*='st-']"),
        }
        time.sleep(INTRUSION_DWELL_S)
    dismissed_id = target if "st-dismissed" in (final or "") else None
    if dismissed_id is None:
        raise RuntimeError(f"intrusion event {target} did not end as dismissed (badge={final})")

    # ⑤ 暂停一路检测，滚到统计区看误报下降率。
    page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
    btn = f'article.cam-card[data-camera-id="{CAM_FP}"] button.toggle-detect'
    with tl.segment("pause_fp_detection", "wait", "点击暂停检测，等待服务端确认") as seg:
        page.locator(btn).scroll_into_view_if_needed()
        page.click(btn)
        wait_until(lambda: (camera_state(CAM_FP) or {}).get("paused") is True, step_timeout_s, "camera paused")
        page.locator(f'article.cam-card[data-camera-id="{CAM_FP}"] .paused-badge').wait_for(
            state="visible", timeout=timeout_ms
        )
        seg["observed"] = {"camera_id": CAM_FP, "paused": True}
    with tl.segment("show_paused", "show", "画面上出现检测已暂停提示") as seg:
        time.sleep(PAUSE_DWELL_S)

    with tl.segment("wait_stats_rate", "wait", "等待统计区返回误报下降率") as seg:
        page.evaluate("document.querySelector('#stats').scrollIntoView({behavior: 'smooth', block: 'start'})")
        page.wait_for_function(
            "() => /%/.test(document.querySelector('#stats-cards')?.innerText || '')",
            timeout=timeout_ms,
        )
        seg["observed"] = {"stats_cards_text": page.inner_text("#stats-cards")}
    with tl.segment("show_stats", "show", "统计区：误报下降率与拦截数") as seg:
        time.sleep(STATS_DWELL_S)
        seg["observed"] = {"stats_cards_text": page.inner_text("#stats-cards")}


# -------------------------------------------------------------------- 后期


def make_card(path: Path, title: str, line: str) -> None:
    """纯色底的字卡：片名与一句话，居中。"""
    from PIL import Image, ImageDraw, ImageFont

    if not FONT_BOLD.exists() or not FONT_REG.exists():
        raise RuntimeError("Microsoft YaHei fonts not found under C:\\Windows\\Fonts")
    img = Image.new("RGB", (VIEWPORT["width"], VIEWPORT["height"]), (16, 20, 26))
    draw = ImageDraw.Draw(img)
    font_title = ImageFont.truetype(str(FONT_BOLD), 128)
    font_line = ImageFont.truetype(str(FONT_REG), 56)
    draw.text((960, 470), title, font=font_title, fill=(240, 240, 240), anchor="mm")
    draw.text((960, 610), line, font=font_line, fill=(242, 142, 43), anchor="mm")
    img.save(path)


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        [ffprobe_bin(), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


def keep_ranges(segments: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    ranges: list[tuple[str, float, float]] = []
    for seg in segments:
        start, end = float(seg["start_s"]), float(seg["end_s"])
        if seg["kind"] == "wait":
            start = max(start, end - WAIT_TAIL_S)
        if end - start > 0.05:
            ranges.append((seg["name"], start, end))
    return ranges


def build_mp4(raw: Path, segments: list[dict[str, Any]], out: Path) -> list[tuple[str, float]]:
    make_card(CARD_TITLE_PNG, CARD_TITLE, CARD_LINE)
    make_card(CARD_END_PNG, CARD_TITLE, CARD_LINE)
    ranges = keep_ranges(segments)

    norm = f"scale={VIEWPORT['width']}:{VIEWPORT['height']},setsar=1,fps={FPS},format=yuv420p"
    parts = [f"[1:v]{norm},setpts=PTS-STARTPTS[c0]"]
    labels = ["[c0]"]
    for i, (_name, start, end) in enumerate(ranges):
        parts.append(f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS,{norm}[v{i}]")
        labels.append(f"[v{i}]")
    parts.append(f"[2:v]{norm},setpts=PTS-STARTPTS[c1]")
    labels.append("[c1]")
    parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[out]")
    graph = ";".join(parts)

    cmd = [
        ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(raw),
        "-loop", "1", "-t", f"{CARD_S}", "-i", str(CARD_TITLE_PNG),
        "-loop", "1", "-t", f"{CARD_S}", "-i", str(CARD_END_PNG),
        "-filter_complex", graph,
        "-map", "[out]", "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return [(name, round(end - start, 2)) for name, start, end in ranges]


# ------------------------------------------------------- SOP 段补录与拼接 (v2)


def _run_sop_steps(page: Any, tl: Timeline, step_timeout_s: float) -> None:
    timeout_ms = step_timeout_s * 1000
    with tl.segment("load_wall", "wait", "打开巡检台，等待两路画面出图"):
        page.goto(BASE + "/", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => { const imgs = [...document.querySelectorAll('img.stream')];"
            " return imgs.length === 2 && imgs.every(i => i.naturalWidth > 0); }",
            timeout=timeout_ms,
        )

    with tl.segment("sop_panel_show", "show", "SOP 面板：选择入场作业准备与样例闯入通道") as seg:
        page.locator("#sop-panel").scroll_into_view_if_needed()
        page.select_option("#sop-select", "entry_prep")
        page.select_option("#sop-camera", CAM_INTRUSION)
        seg["observed"] = {"sop": "entry_prep", "camera": CAM_INTRUSION}
        time.sleep(3.0)

    triggered_at_ms = time.time() * 1000
    with tl.segment("trigger_sop", "wait", "点击触发检查，等待每步判定结束") as seg:
        page.click("#sop-trigger")

        def finished_run() -> dict[str, Any] | None:
            for item in http_json("/api/sop/runs")["items"]:
                if item["created_ms"] >= triggered_at_ms - 2000 and item["status"] != "running":
                    return item
            return None

        run = wait_until(finished_run, step_timeout_s, "SOP run finished")
        seg["observed"] = {
            "run_id": run["id"],
            "status": run["status"],
            "failure_reason": run["failure_reason"],
            "steps": [(s["step_id"], s["status"], s["evidence"], s["approximate"]) for s in run["steps"]],
        }
        if run["status"] != "completed":
            raise RuntimeError(f"SOP run ended as {run['status']}: {run['failure_reason']}")

    with tl.segment("sop_results_show", "show", "逐步骤判定结果（通过 / 不通过 / 未知）") as seg:
        page.locator(".run-row").first.click()
        n_steps = len(run["steps"])
        page.wait_for_function(
            f"() => document.querySelectorAll('#sop-detail .step').length >= {n_steps}",
            timeout=timeout_ms,
        )
        seg["observed"] = {"run_id": run["id"], "rendered_steps": n_steps}
        time.sleep(SOP_DWELL_S)


def record_sop(step_timeout_s: float) -> tuple[Path, list[dict[str, Any]]]:
    from playwright.sync_api import sync_playwright

    sop_raw_dir = RAW_DIR / "sop"
    sop_raw_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(
            viewport=VIEWPORT,
            record_video_dir=str(sop_raw_dir),
            record_video_size=VIEWPORT,
        )
        page = ctx.new_page()
        tl = Timeline(time.monotonic())
        try:
            _run_sop_steps(page, tl, step_timeout_s)
        finally:
            ctx.close()
            video_path = Path(page.video.path()) if page.video else None
            browser.close()
    if video_path is None or not video_path.exists():
        raise RuntimeError("playwright did not produce a video file")
    return video_path, tl.segments


def build_clip(raw: Path, segments: list[dict[str, Any]], out: Path) -> None:
    """只按打点剪出展示段，不加字卡（用于插入正片中间）。"""
    norm = f"scale={VIEWPORT['width']}:{VIEWPORT['height']},setsar=1,fps={FPS},format=yuv420p"
    ranges = keep_ranges(segments)
    parts: list[str] = []
    labels: list[str] = []
    for i, (_name, start, end) in enumerate(ranges):
        parts.append(f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS,{norm}[v{i}]")
        labels.append(f"[v{i}]")
    parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[out]")
    cmd = [
        ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(raw),
        "-filter_complex", ";".join(parts),
        "-map", "[out]", "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out),
    ]
    subprocess.run(cmd, check=True)


def v1_split_point(marks_path: Path) -> float:
    """返回 v1 成片中"③ 徽章翻转段"结束的时刻（秒）。SOP 段插在此处之后。"""
    marks = json.loads(marks_path.read_text(encoding="utf-8"))
    t = CARD_S
    for name, start, end in keep_ranges(marks["segments"]):
        t += end - start
        if name == "show_intrusion_flip":
            return t
    raise RuntimeError("show_intrusion_flip not found in v1 marks")


def splice_v2(v1: Path, marks_path: Path, sop_clip: Path, out: Path) -> float:
    split = v1_split_point(marks_path)
    total = probe_duration(v1)
    norm = f"scale={VIEWPORT['width']}:{VIEWPORT['height']},setsar=1,fps={FPS},format=yuv420p"
    graph = (
        f"[0:v]trim=start=0:end={split:.3f},setpts=PTS-STARTPTS,{norm}[a];"
        f"[1:v]{norm},setpts=PTS-STARTPTS[b];"
        f"[0:v]trim=start={split:.3f}:end={total:.3f},setpts=PTS-STARTPTS,{norm}[c];"
        "[a][b][c]concat=n=3:v=1:a=0[out]"
    )
    cmd = [
        ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(v1), "-i", str(sop_clip),
        "-filter_complex", graph,
        "-map", "[out]", "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return split


def run_sop_only(step_timeout_s: float) -> int:
    if port_in_use():
        print(f"port {PORT} is already in use; stop the other server first", file=sys.stderr)
        return 2
    server = start_server()
    try:
        wait_server_ready(server)
        raw, segments = record_sop(step_timeout_s)
    except Exception as exc:
        print(f"SOP recording failed: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_server(server)
    SOP_MARKS.write_text(
        json.dumps({"raw_video": str(raw), "segments": segments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    build_clip(raw, segments, SOP_CLIP)
    split = splice_v2(FINAL_MP4, MARKS_PATH, SOP_CLIP, SOP_OUT)
    print(f"output: {SOP_OUT}")
    print(f"duration_s: {probe_duration(SOP_OUT):.2f}")
    print(f"v1 splice point_s: {split:.2f}")
    for name, start, end in keep_ranges(segments):
        print(f"sop kept {name}: {end - start:.2f}s")
    return 0


# -------------------------------------------------------------------- 入口


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="录制 Chimera Patrol 演示视频")
    parser.add_argument("--postprocess-only", action="store_true", help="只用已有录屏与打点生成 mp4")
    parser.add_argument("--sop-only", action="store_true", help="只录 SOP 段，并拼入 v1 生成 demo_v2.mp4")
    parser.add_argument("--step-timeout-s", type=float, default=900.0, help="单步等待真实结果的上限（秒）")
    args = parser.parse_args()

    if args.sop_only:
        return run_sop_only(args.step_timeout_s)

    if args.postprocess_only:
        marks = json.loads(MARKS_PATH.read_text(encoding="utf-8"))
        raw = Path(marks["raw_video"])
        segments = marks["segments"]
    else:
        if port_in_use():
            print(f"port {PORT} is already in use; stop the other server first", file=sys.stderr)
            return 2
        server = start_server()
        try:
            wait_server_ready(server)
            raw, segments = record(args.step_timeout_s)
        except Exception as exc:  # 记录已完成的打点，便于如实汇报卡点
            OUT.mkdir(parents=True, exist_ok=True)
            partial = {"error": f"{type(exc).__name__}: {exc}", "raw_video": None, "segments": []}
            MARKS_PATH.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"recording failed: {exc}", file=sys.stderr)
            return 1
        finally:
            stop_server(server)
        MARKS_PATH.write_text(
            json.dumps({"raw_video": str(raw), "segments": segments}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    kept = build_mp4(raw, segments, FINAL_MP4)
    print(f"output: {FINAL_MP4}")
    print(f"duration_s: {probe_duration(FINAL_MP4):.2f}")
    for name, length in kept:
        print(f"kept {name}: {length:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
