"""ffprobe every Animal Kingdom (video grounding) video: duration, fps, resolution, codec; estimate 5 s chunk count.

  python 04_video_generation/scripts/ak_probe.py --root <.../animal_kingdom/dataset> --out <.../se2_base256_fps8/probe.json> --workers 3
"""
import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--out", required=True)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--chunk_s", type=float, default=5.0)
p.add_argument("--fps", type=float, default=8.0)
args = p.parse_args()


def probe(name):
    path = os.path.join(args.root, name)
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
           "-of", "json", path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = {"video_id": os.path.splitext(name)[0], "file": name, "bytes": os.path.getsize(path)}
    if r.returncode != 0:
        out["error"] = r.stderr.strip()[-500:]
        return out
    j = json.loads(r.stdout)
    st = (j.get("streams") or [{}])[0]
    if not st:
        out["error"] = "no video stream"
        return out
    out.update(codec=st.get("codec_name"), width=st.get("width"), height=st.get("height"),
               r_fps=float(Fraction(st.get("r_frame_rate", "0/1"))) if st.get("r_frame_rate", "0/0") != "0/0" else None,
               avg_fps=float(Fraction(st.get("avg_frame_rate", "0/1"))) if st.get("avg_frame_rate", "0/0") != "0/0" else None,
               nb_frames=int(st["nb_frames"]) if st.get("nb_frames", "N/A") != "N/A" else None,
               stream_duration=float(st["duration"]) if st.get("duration", "N/A") != "N/A" else None,
               format_duration=float(j.get("format", {}).get("duration", "nan")))
    return out


names = sorted(f for f in os.listdir(args.root) if f.endswith(".mp4"))
with ThreadPoolExecutor(args.workers) as ex:
    rows = list(ex.map(probe, names))
ok = [r for r in rows if "error" not in r]
bad = [r for r in rows if "error" in r]
per = int(round(args.chunk_s * args.fps))
lat_bytes = 256 * 384 * 2
dur = [r["stream_duration"] or r["format_duration"] for r in ok]
chunks = [int((d * args.fps + 1e-6) // per) for d in dur]
short = [r["video_id"] for r, d in zip(ok, dur) if d < args.chunk_s]
summ = {
    "n_files": len(rows), "n_ok": len(ok), "n_errors": len(bad), "errors": bad,
    "total_bytes": sum(r["bytes"] for r in rows),
    "duration_s": {"total": sum(dur), "min": min(dur), "max": max(dur), "mean": sum(dur) / len(dur),
                   "median": sorted(dur)[len(dur) // 2]},
    "n_short_lt5s": len(short), "short_lt5s": short,
    "expected_chunks": sum(chunks),
    "expected_GB": sum(chunks) * per * lat_bytes / 1e9,
    "fps_hist": Counter(round(r["avg_fps"] or 0, 2) for r in ok).most_common(20),
    "res_hist": Counter(f"{r['width']}x{r['height']}" for r in ok).most_common(20),
    "codec_hist": Counter(r["codec"] for r in ok).most_common(),
    "max_stream_fmt_dur_diff": max(abs((r["stream_duration"] or r["format_duration"]) - r["format_duration"]) for r in ok),
}
json.dump({"summary": summ, "videos": rows}, open(args.out, "w"), indent=1)
s = dict(summ)
s.pop("errors"); s.pop("short_lt5s")
print(json.dumps(s, indent=1))
print("errors:", [(r["video_id"], r["error"][:120]) for r in bad][:20])
print("short:", short[:30])
