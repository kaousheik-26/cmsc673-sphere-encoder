"""Spectrogram tile + its audio -> short mp4 with a moving playhead, for embedding sound in Canva slides."""
import json, subprocess, soundfile as sf, imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()
R = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"
jobs = []
info = json.load(open(f"{R}/page/slides/s19/s19_info.json"))
for c in info["classes"]:
    for k in ["gt", "s1", "s2"]:
        src = c["tiles"][k]["source"]; src = src if src.startswith("/") else f"{R}/{src}"
        jobs.append((f"{R}/page/slides/s19/{c['cls']}_{k}.png", src, f"{R}/page/slides/av/s19_{c['cls']}_{k}.mp4"))
for c in ["sheep_bleat", "cow_moo", "cat_meow"]:
    for w in "td":
        jobs.append((f"{R}/page/slides/s20/{w}_{c}.png", f"{R}/page/its/m/{w}_test_{c}.mp3", f"{R}/page/slides/av/s20_{c}_{w}.mp4"))
for png, aud, out in jobs:
    dur = sf.info(aud).duration
    if "/s19/" in png: dur = min(dur, 768 * 256 / 22050)
    fc = (f"[0:v]format=yuv420p[bg];color=c=white:s=4x16[ph0];[ph0]scale=4:ih[ph];"
          f"[bg][ph]overlay=x='(main_w-4)*t/{dur:.3f}':y=0[v]")
    fc = f"[0:v]format=rgb24[bg];color=c=white:s=4x{{H}}:r=25[ph];[bg][ph]overlay=x='(main_w-4)*t/{dur:.3f}':y=0,format=yuv420p[v]"
    from PIL import Image
    H = Image.open(png).size[1]
    cmd = [FF, "-y", "-loglevel", "error", "-loop", "1", "-framerate", "25", "-i", png, "-i", aud,
           "-filter_complex", fc.replace("{H}", str(H)), "-map", "[v]", "-map", "1:a", "-t", f"{dur:.3f}",
           "-c:v", "libx264", "-tune", "stillimage", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
           "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    print(out.split("/")[-1], f"{dur:.2f}s")
