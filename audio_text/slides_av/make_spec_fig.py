"""Slide figure: the mel spectrogram of one data15 test clip (a cat meow), plain and annotated.

Run from the se2_audio_text dir. Computes the BigVGAN mel (audiomel.mel_spectrogram, first 768 frames = 8.9 s),
finds four features in the data (a silent gap, an event onset, the loudest point, harmonic peaks), and draws callouts.
Layout is specified in "1x pixels" of a 1700 x 700 frame (saved at 2x, 3400 x 1400). Writes
page/slides/spec_plain.png, spec_annotated.png and spec_info.json (feature positions in 1x px, for placing slide
elements), and prints text boxes that leave the frame, overlap each other or sit on the spectrogram.
The frame numbers below (onset search window, gap seed frame, harmonic frame) were picked for this clip.
Input: data15/wav/4yZ5QO3RZzw_7000.wav. Usage (from se2_audio_text, which has scripts/ and page/slides/):
  python <path to audio_text>/slides_av/make_spec_fig.py   (no arguments)"""
import sys, json, numpy as np, torch, soundfile as sf, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import uniform_filter
import librosa
sys.path.insert(0, 'scripts')
from audiomel import mel_spectrogram, LO, FRAMES, SR, HOP, FMAX
HI = 1.5  # top of the colour scale in natural-log mel (same hi as data15/meta.json); bottom = LO
CLIP = '4yZ5QO3RZzw_7000'; CLS = 'cat_meow'
OUT = 'page/slides'
TEAL, NAVY, GREY = '#137f83', '#14253e', '#526276'
PX = 0.72  # pt per 1x pixel (dpi 100 at 1x)
plt.rcParams['font.family'] = 'DejaVu Sans'

w, sr = sf.read(f'data15/wav/{CLIP}.wav', dtype='float32')
if w.ndim > 1: w = w.mean(1)
m = mel_spectrogram(torch.from_numpy(w)[None])[0][:, :FRAMES].numpy()  # [80, 768] natural-log mel (wav is 22.05 kHz)
v = ((m - LO) / (HI - LO)).clip(0, 1)  # [0, 1] for the colour map
NB, NF = m.shape
dur = NF * HOP / SR  # seconds shown (~8.92)

# ---------- plain ----------
fig = plt.figure(figsize=(7.68, 2.0), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
ax.imshow(v, origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=1, interpolation='bilinear')
fig.savefig(f'{OUT}/spec_plain.png', dpi=200); plt.close(fig)

# ---------- features from data ----------
# e = log of the mel magnitude summed over bands, per frame; es = 5-frame moving average of e
e = np.log(np.exp(m).sum(0)); es = np.convolve(e, np.ones(5) / 5, 'same')
# onset: first frame in 395-429 where raw energy e exceeds the midpoint of the mean levels in frames 390-402 (before)
# and 410-429 (after)
pre, post = e[390:403].mean(), e[410:430].mean(); thr = (pre + post) / 2
on = next(f for f in range(395, 430) if e[f] > thr)
on_band = int(m[:, on:on + 5].mean(1).argmax())  # strongest band in the 5 frames after the onset (where the dot goes)
# silence: run of low energy containing frame 228
low = es < -0.8  # "low energy" threshold on the smoothed log energy
a = 228
while low[a - 1]: a -= 1
b = 228
while low[b + 1]: b += 1
gap = (a, b)
# harmonics: spectral peaks at frame 760
HF = 760
c = m[:, HF]
# local maxima over bands that are > 1.5 (natural log, ~13 dB) above the frame's median, ignoring bands 0-8
harm = [k for k in range(1, NB - 1) if c[k] > c[k - 1] and c[k] > c[k + 1] and c[k] > np.median(c) + 1.5 and k > 8]
# loudest point
sm = uniform_filter(m, 5); lb, lf = np.unravel_index(sm.argmax(), sm.shape)  # (band, frame) of the max of a 5x5 box-filtered mel
print('onset', on, on_band, 'gap', gap, 'harm', harm, 'loud', lb, lf)

# ---------- layout (1x pixels) ----------
H1, H2, TK, YL = 42, 36, 36, 40          # heading, sub-caption, tick, rotated y label (px at 1x)
X0, X1, Y0, Y1 = 200, 1260, 135, 450  # spectrogram box in the 1700 x 700 frame (y grows downwards)
fx = lambda f: X0 + (f + 0.5) / NF * (X1 - X0)          # frame centre -> x
by = lambda k: Y1 - (k + 0.5) / NB * (Y1 - Y0)          # band centre -> y
fig = plt.figure(figsize=(17, 7), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1700); ax.set_ylim(700, 0); ax.axis('off')
fig.patch.set_facecolor('white')
ax.imshow(v, origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=1, interpolation='bilinear',
          extent=(X0, X1, Y1, Y0))
ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, lw=1 * PX, ec=GREY))
TEXTS = []  # every text artist, for the overlap check at the end
def txt(x, y, t, size, **kw):
    """Text at (x, y) in 1x px with font size given in 1x px (converted to pt by PX); returns the artist."""
    kw.setdefault('va', 'baseline'); kw.setdefault('color', GREY)
    TEXTS.append(ax.text(x, y, t, fontsize=size * PX, **kw)); return TEXTS[-1]
def lab(x, y, t1, subs=(), ha='left'):
    """Callout label: bold heading t1 at baseline y, then each sub-caption 44 px below and 40 px apart."""
    txt(x, y, t1, H1, weight='bold', color=NAVY, ha=ha)
    for i, t in enumerate(subs): txt(x, y + 44 + 40 * i, t, H2, ha=ha)
# teal leader line through the points (xs, ys), and a hollow teal dot marking a feature
def line(xs, ys): ax.plot(xs, ys, color=TEAL, lw=2 * PX, solid_capstyle='round', solid_joinstyle='round')
def dot(x, y): ax.plot([x], [y], 'o', ms=11 * PX, mfc='white', mec=TEAL, mew=2.5 * PX)

# x axis (unit on each tick so no separate "time (s)" label is needed)
for s in range(0, 9, 2):
    x = X0 + s / dur * (X1 - X0)
    ax.plot([x, x], [Y1, Y1 + 8], color=GREY, lw=1 * PX)
    txt(x - (4 if s == 0 else 0), Y1 + 44, f'{s} s', TK, ha='left' if s == 0 else 'center')
# y axis (slaney mel, fmin 0, fmax FMAX)
cent = librosa.mel_frequencies(NB + 2, fmin=0, fmax=FMAX)[1:-1]  # centre frequency (Hz) of each of the 80 mel bands
def hz_y(h):
    """Frequency in Hz -> y (1x px), interpolating between band centres; 0 Hz maps to the bottom edge."""
    if h <= 0: return by(-0.5)
    return by(float(np.clip(np.interp(h, cent, np.arange(NB)), -0.5, NB - 0.5)))
YT = [(0, '0'), (1000, '1k'), (4000, '4k'), (8000, '8k')]
for h, t in YT:
    y = hz_y(h)
    ax.plot([X0 - 8, X0], [y, y], color=GREY, lw=1 * PX)
    txt(X0 - 14, y, t, TK, ha='right', va='center_baseline')
txt(X0 - 14, Y0 - 30, 'Hz', TK, ha='right')
# callout: low -> high frequency (rotated, left margin)
AXX = 88
ax.annotate('', xy=(AXX, Y0 + 4), xytext=(AXX, Y1 - 4),
            arrowprops=dict(arrowstyle='-|>', color=TEAL, lw=2 * PX, mutation_scale=20))
txt(40, (Y0 + Y1) / 2, 'Low → high frequency', YL, rotation=90, weight='bold', color=NAVY, ha='center', va='center')

info = {'clip': f'data15/wav/{CLIP}.wav', 'class': CLS, 'hi': HI, 'frame': [1700, 700],
        'spectrogram_box': [X0, Y0, X1, Y1], 'features': {}}

# 1. silence (top band, bracket over gap)
ga, gb = fx(gap[0] - 0.5), fx(gap[1] + 0.5); gc = (ga + gb) / 2; BY = Y0 - 12
line([ga, ga, gb, gb], [Y0 - 2, BY, BY, Y0 - 2]); line([gc, gc], [BY, 96])
lab(gc, 40, 'Silence between events', ['dark = little energy'])
# sub-caption sits on the leader's right; move sub to same line? -> keep, leader stops below sub
info['features']['silence'] = {'frames': list(map(int, gap)), 'seconds': [gap[0] * HOP / SR, (gap[1] + 1) * HOP / SR],
                               'bracket_x': [round(ga, 1), round(gb, 1)], 'point': [round(gc, 1), BY]}
# 2. onset (bottom band)
LB = 590  # heading baseline in bottom band
ox, oy = fx(on), by(on_band)
line([ox, ox], [oy, LB - 40]); dot(ox, oy)
lab(ox, LB, 'Event onset', ['energy jumps'], ha='right')
info['features']['onset'] = {'frame': int(on), 'seconds': on * HOP / SR, 'band': on_band, 'point': [round(ox, 1), round(oy, 1)]}
# 3. loudness (bottom band) at loudest point
lx, ly = fx(lf), by(lb)
line([lx, lx], [ly, LB - 40]); dot(lx, ly)
lab(lx, LB, 'Loudness = brightness')
CB = (lx, LB + 14, 260, 18)
ax.imshow(np.linspace(0, 1, 256)[None], cmap='magma', aspect='auto', extent=(CB[0], CB[0] + CB[2], CB[1] + CB[3], CB[1]))
ax.add_patch(Rectangle(CB[:2], CB[2], CB[3], fill=False, lw=1 * PX, ec=GREY))
txt(CB[0] - 0, CB[1] + CB[3] + 40, 'quiet', H2, ha='left')
txt(CB[0] + CB[2], CB[1] + CB[3] + 40, 'loud', H2, ha='right')
info['features']['loudness'] = {'frame': int(lf), 'band': int(lb), 'point': [round(lx, 1), round(ly, 1)],
                                'colourbar_box': [round(CB[0], 1), CB[1], round(CB[0] + CB[2], 1), CB[1] + CB[3]]}
# 4. harmonics (right column, ticks at harmonic bands at right edge)
hy = [by(k) for k in harm]; SX = X1 + 18
for y in hy: line([X1 + 3, SX], [y, y])
line([SX, SX], [min(hy), max(hy)]); my = (min(hy) + max(hy)) / 2
line([SX, X1 + 50], [my, my])
lab(X1 + 62, my + 14, 'Harmonics', ['pitch +', 'overtones'])
info['features']['harmonics'] = {'frame': HF, 'bands': harm, 'hz': [round(float(cent[k])) for k in harm],
                                 'points': [[round(X1, 1), round(y, 1)] for y in hy]}
info['features']['freq_axis'] = {'arrow': [[AXX, Y1 - 4], [AXX, Y0 + 4]],
                                 'ticks_hz_y': {str(h): round(float(hz_y(h)), 1) for h, _ in YT}}
info['font_px_at_1x'] = {'heading': H1, 'sub': H2, 'ticks': TK, 'y_label': YL}

# ---------- overlap / clip check (1x px) ----------
fig.canvas.draw(); r = fig.canvas.get_renderer(); sc = 1700 / fig.bbox.width  # sc: display px -> 1x px
boxes = []
for t in TEXTS:
    b = t.get_window_extent(r); x0, x1 = b.x0 * sc, b.x1 * sc; y0, y1 = 700 - b.y1 * sc, 700 - b.y0 * sc
    boxes.append((t.get_text(), x0, y0, x1, y1))
    if x0 < 2 or x1 > 1698 or y0 < 2 or y1 > 698: print('CLIP', t.get_text(), round(x0), round(y0), round(x1), round(y1))
for i in range(len(boxes)):
    for j in range(i + 1, len(boxes)):
        a, b_ = boxes[i], boxes[j]
        if a[1] < b_[3] and b_[1] < a[3] and a[2] < b_[4] and b_[2] < a[4]: print('OVERLAP', a[0], '|', b_[0])
    a = boxes[i]
    if a[1] < X1 and X0 < a[3] and a[2] < Y1 and Y0 < a[4]: print('ON IMAGE', a[0])
for bx in boxes: print(bx[0], [round(z) for z in bx[1:]])
fig.savefig(f'{OUT}/spec_annotated.png', dpi=200, facecolor='white'); plt.close(fig)
json.dump(info, open(f'{OUT}/spec_info.json', 'w'), indent=1)
