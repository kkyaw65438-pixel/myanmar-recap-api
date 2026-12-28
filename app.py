import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import uuid
from pathlib import Path
from typing import Optional

import edge_tts
from deep_translator import GoogleTranslator
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont

WORK_ROOT = Path(os.environ.get("MR_WORK_DIR", "/tmp/myanmar_recap_jobs"))
WORK_ROOT.mkdir(parents=True, exist_ok=True)

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansMyanmar-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMyanmar-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansMyanmar-Bold.ttf",
]
FONT_PATH = next((p for p in FONT_CANDIDATES if os.path.exists(p)), None)

VOICE_MAP = {
    "thiha_drama":    ("my-MM-ThihaNeural", "-4Hz"),
    "nilar_story":    ("my-MM-NilarNeural", "+2Hz"),
    "nilar_news":     ("my-MM-NilarNeural", "+0Hz"),
    "thiha_suspense": ("my-MM-ThihaNeural", "-8Hz"),
    "ko_aung":        ("my-MM-ThihaNeural", "-2Hz"),
    "may_casual":     ("my-MM-NilarNeural", "+4Hz"),
}

app = FastAPI(title="MyanmarRecap Backend API", version="1.0.0")

# Allow Google Sites, Canvas, Vercel, localhost, etc.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_WHISPER_MODEL = None

def get_whisper():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel
        size = os.environ.get("WHISPER_MODEL", "small")
        _WHISPER_MODEL = WhisperModel(size, device="auto", compute_type="int8")
    return _WHISPER_MODEL

def run_cmd(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1200:] or f"Failed: {' '.join(cmd)}")
    return proc.stdout

def probe_video(path: Path):
    data = json.loads(run_cmd([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(path)
    ]))
    dur = float(data["format"]["duration"])
    vs = next(s for s in data["streams"] if s["codec_type"] == "video")
    return int(vs["width"]), int(vs["height"]), dur

def get_audio_dur(path: Path) -> float:
    return float(run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ]).strip())

def build_atempo(ratio: float) -> str:
    parts = []
    r = max(0.5, min(3.0, ratio))
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    parts.append(f"atempo={r:.4f}")
    return ",".join(parts)

def hex_to_rgba(hex_str: str, alpha: int = 255):
    h = (hex_str or "#ffffff").lstrip("#")
    if len(h) != 6:
        return (255, 255, 255, alpha)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)

def render_caption_png(
    text: str,
    width: int,
    height: int,
    font_size: int,
    text_color: str,
    outline_color: str,
    outline_w: int,
    show_box: bool,
    position: str,
    out_png: Path,
):
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if not text.strip():
        img.save(out_png)
        return
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, font_size) if FONT_PATH else ImageFont.load_default()
    clean = text.replace("—", "-").strip()
    wrapped = textwrap.wrap(clean, width=max(14, int(width / (font_size * 0.66))))[:2]
    display = "\n".join(wrapped) if wrapped else clean

    bbox = draw.multiline_textbbox((0, 0), display, font=font, align="center", spacing=8)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (width - tw) // 2
    cy = int(height * (0.50 if position == "middle" else 0.80))
    ty = max(10, cy - th // 2 - bbox[1])

    if show_box:
        px, py = 24, 14
        draw.rounded_rectangle(
            [max(10, tx - px), max(10, cy - th // 2 - py), min(width - 10, tx + tw + px), min(height - 10, cy + th // 2 + py)],
            radius=18, fill=(8, 12, 22, 215), outline=(255, 214, 112, 160), width=2
        )
    draw.multiline_text(
        (tx, ty), display, font=font,
        fill=hex_to_rgba(text_color, 255),
        align="center", spacing=8,
        stroke_width=max(0, outline_w),
        stroke_fill=hex_to_rgba(outline_color, 255),
    )
    img.save(out_png)

def translate_cues(cues, target_lang: str, gemini_key: str):
    if not cues:
        return cues
    if target_lang in ("my", "မြန်မာ"):
        tgt_code, tgt_name = "my", "natural spoken Burmese (စကားပြောပုံစံ)"
    elif target_lang in ("th", "ไทย"):
        tgt_code, tgt_name = "th", "natural spoken Thai"
    else:
        tgt_code, tgt_name = "en", "natural spoken English"

    key = (gemini_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if key:
        try:
            from google import genai
            client = genai.Client(api_key=key)
            numbered = "\n".join([f"{i+1}. {c['orig']}" for i, c in enumerate(cues)])
            prompt = (
                f"Translate each numbered line below into {tgt_name} for short-form video dubbing. "
                "Keep each line concise to match original timing. Return ONLY numbered lines (1. ..., 2. ...).\n\n"
                + numbered
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            mapped = {}
            for line in (resp.text or "").splitlines():
                m = re.match(r"^(\d+)[.)]\s*(.+)$", line.strip())
                if m:
                    mapped[int(m.group(1))] = m.group(2).strip()
            if len(mapped) >= max(1, len(cues) // 2):
                for i, c in enumerate(cues):
                    c["out"] = mapped.get(i + 1, c["orig"])
                return cues
        except Exception as e:
            print("Gemini fallback:", e)

    tr = GoogleTranslator(source="auto", target=tgt_code)
    for c in cues:
        try:
            c["out"] = tr.translate(c["orig"]) or c["orig"]
        except Exception:
            c["out"] = c["orig"]
    return cues

def build_srt(cues):
    def fmt(s):
        h, m = int(s // 3600), int((s % 3600) // 60)
        sec, ms = int(s % 60), int(round((s - int(s)) * 1000))
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"
    return "\n".join(f"{i}\n{fmt(c['start'])} --> {fmt(c['end'])}\n{c['out']}\n" for i, c in enumerate(cues, 1))

async def _tts(text, voice, rate_str, pitch_str, out_path):
    await edge_tts.Communicate(text=text, voice=voice, rate=rate_str, pitch=pitch_str).save(str(out_path))

class DownloadReq(BaseModel):
    url: str

@app.get("/api/health")
def health():
    return {"ok": True, "font": bool(FONT_PATH), "service": "MyanmarRecap Backend"}

@app.post("/api/download")
def api_download(req: DownloadReq):
    url = (req.url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Valid http/https URL required")

    job_id = uuid.uuid4().hex[:12]
    job_dir = WORK_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(job_dir / "source.%(ext)s")

    try:
        run_cmd([
            "yt-dlp",
            "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
            "--merge-output-format", "mp4",
            "--no-playlist",
            "-o", out_tmpl,
            url,
        ])
        mp4s = list(job_dir.glob("source*.mp4"))
        if not mp4s:
            raise RuntimeError("No MP4 output returned by yt-dlp")
        src = mp4s[0]
        w, h, dur = probe_video(src)
        return {
            "job_id": job_id,
            "filename": src.name,
            "width": w,
            "height": h,
            "duration": round(dur, 2),
            "video_url": f"/api/file/{job_id}/{src.name}",
        }
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Download failed: {e}")

@app.post("/api/dub")
async def api_dub(
    job_id: Optional[str] = Form(None),
    video: Optional[UploadFile] = File(None),
    voice_key: str = Form("thiha_drama"),
    speed_pct: int = Form(20),
    pitch_hz: int = Form(0),
    lang: str = Form("မြန်မာ"),
    show_captions: bool = Form(True),
    full_band: bool = Form(False),
    text_size: int = Form(26),
    text_color: str = Form("#fde047"),
    outline_color: str = Form("#000000"),
    outline_width: int = Form(3),
    cap_box: bool = Form(False),
    position: str = Form("bottom"),
    mirror: bool = Form(False),
    hide_logo: bool = Form(True),
    gemini_key: str = Form(""),
    manual_script: str = Form(""),
):
    if job_id and (WORK_ROOT / job_id / "source.mp4").exists():
        job_dir = WORK_ROOT / job_id
        src = job_dir / "source.mp4"
    elif video is not None:
        job_id = uuid.uuid4().hex[:12]
        job_dir = WORK_ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        src = job_dir / "source.mp4"
        with open(src, "wb") as f:
            shutil.copyfileobj(video.file, f)
    else:
        raise HTTPException(status_code=400, detail="Provide job_id or video upload")

    try:
        w, h, v_dur = probe_video(src)
        if manual_script.strip():
            lines = [l.strip() for l in manual_script.splitlines() if l.strip()]
            step = v_dur / max(1, len(lines))
            cues = [{"start": i * step, "end": (i + 1) * step, "orig": l, "out": l} for i, l in enumerate(lines)]
        else:
            model = get_whisper()
            segs, _ = model.transcribe(str(src), vad_filter=True, beam_size=1, without_timestamps=False)
            cues = [{"start": float(s.start), "end": float(s.end), "orig": s.text.strip()} for s in segs if s.text.strip()]
            if not cues:
                raise RuntimeError("No speech detected in video")
            cues = translate_cues(cues, lang, gemini_key)

        full_text = " ".join(c["out"] for c in cues)
        voice_name, base_pitch = VOICE_MAP.get(voice_key, VOICE_MAP["thiha_drama"])
        rate_str = f"{speed_pct:+d}%"
        p_num = int(base_pitch.replace("Hz", "")) + int(pitch_hz)
        pitch_str = f"{p_num:+d}Hz"

        raw_vo = job_dir / "vo_raw.mp3"
        await _tts(full_text, voice_name, rate_str, pitch_str, raw_vo)
        a_dur = get_audio_dur(raw_vo)
        tempo = build_atempo(a_dur / max(1.0, v_dur))

        filter_parts = []
        v_chain = "[0:v]"
        # Fast Render: cap width to 720p for 3x faster encoding on 0.1 CPU
        if w > 720:
            nh = int(round((h * 720 / w) / 2) * 2)
            filter_parts.append(f"{v_chain}scale=720:{nh}[v_sc]")
            v_chain = "[v_sc]"
            w, h = 720, nh
        if mirror:
            filter_parts.append(f"{v_chain}hflip[v_mr]")
            v_chain = "[v_mr]"
        if full_band:
            by, bh = int(h * 0.72), int(h * 0.14)
            filter_parts.append(f"{v_chain}drawbox=x=0:y={by}:w=iw:h={bh}:color=black@0.85:t=fill[v_bd]")
            v_chain = "[v_bd]"

        cap_inputs = []
        if show_captions:
            cdir = job_dir / "caps"
            cdir.mkdir(exist_ok=True)
            for idx, c in enumerate(cues[:60], start=1):
                cpng = cdir / f"c_{idx}.png"
                render_caption_png(c["out"], w, h, text_size, text_color, outline_color, outline_width, cap_box, position, cpng)
                cap_inputs.extend(["-i", str(cpng)])
                nxt = f"[vc{idx}]"
                st, en = c["start"], min(v_dur, max(c["start"] + 0.3, c["end"]))
                filter_parts.append(f"{v_chain}[{idx}:v]overlay=0:0:enable='between(t,{st:.2f},{en:.2f})'{nxt}")
                v_chain = nxt

        aud_idx = (len(cap_inputs) // 2) + 1
        filter_parts.append(f"[{aud_idx}:a]{tempo},loudnorm=I=-14:TP=-1.5:LRA=11[aout]")

        out_mp4 = job_dir / "output_recap.mp4"
        srt_file = job_dir / "output_recap.srt"
        srt_file.write_text(build_srt(cues), encoding="utf-8")

        run_cmd([
            "ffmpeg", "-y", "-i", str(src), *cap_inputs, "-i", str(raw_vo),
            "-t", f"{v_dur:.2f}", "-filter_complex", ";".join(filter_parts),
            "-map", v_chain, "-map", "[aout]",
            "-c:v", "libx264", "-crf", "26", "-preset", "ultrafast", "-tune", "fastdecode", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(out_mp4),
        ])

        return {
            "job_id": job_id,
            "duration": round(v_dur, 2),
            "cues": len(cues),
            "output_url": f"/api/file/{job_id}/output_recap.mp4",
            "srt_url": f"/api/file/{job_id}/output_recap.srt",
            "script": full_text,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dubbing failed: {e}")

@app.get("/api/file/{job_id}/{filename}")
def get_file(job_id: str, filename: str):
    path = (WORK_ROOT / job_id / filename).resolve()
    if not str(path).startswith(str(WORK_ROOT.resolve())) or not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, filename=filename)

class PreviewVoiceReq(BaseModel):
    voice_key: str = "thiha_drama"
    speed_pct: int = 0
    pitch_hz: int = 0
    text: str = "မင်္ဂလာပါ၊ မြန်မာ Recap နမူနာ အသံပါ။"

@app.post("/api/preview_voice")
async def api_preview_voice(req: PreviewVoiceReq):
    voice, base_pitch = VOICE_MAP.get(req.voice_key, VOICE_MAP["thiha_drama"])
    base_p = int(base_pitch.replace("Hz", "").replace("+", "") or "0")
    total_pitch = max(-30, min(30, base_p + int(req.pitch_hz or 0)))
    rate_pct = max(-40, min(80, int(req.speed_pct or 0)))
    sample_text = (req.text or "မင်္ဂလာပါ").strip()[:160]
    tmp_id = uuid.uuid4().hex[:10]
    out_mp3 = WORK_ROOT / f"preview_{tmp_id}.mp3"
    comm = edge_tts.Communicate(
        text=sample_text,
        voice=voice,
        rate=f"{rate_pct:+d}%",
        pitch=f"{total_pitch:+d}Hz",
    )
    await comm.save(str(out_mp3))
    return FileResponse(out_mp3, media_type="audio/mpeg", filename="preview.mp3")
