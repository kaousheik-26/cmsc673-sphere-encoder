#!/usr/bin/env bash
# Render the SE2 image-to-video methodology animations (Manim Community) into presentation/manim/out/<Scene>.mp4.
#
# Run it on a COMPUTE node, inside an allocation you already hold (never on the login node):
#
#   srun --jobid=<job> --overlap -c 8 --mem=16G \
#        bash /fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder/presentation/manim/render.sh
#
#   # only some scenes:
#   srun --jobid=<job> --overlap -c 8 --mem=16G bash .../presentation/manim/render.sh Journey FrameNetPF
#
#   # quick low-res preview (480p15) of one scene:
#   QUALITY=l FPS=15 srun --jobid=<job> --overlap -c 8 --mem=16G bash .../presentation/manim/render.sh SE2Sphere
#
# It needs no GPU. Steps:
#   (a) creates a NEW conda env at $MANIM_PREFIX (default /fs/nexus-scratch/aryanvib/pylibs/manim) from conda-forge
#       only and installs Manim there (first run only, needs internet). No existing env is touched.
#   (b) checks that latex + dvisvgm can compile the scenes' TeX template; if not, sets SE2_NO_LATEX=1 so every
#       equation is drawn with plain Text instead of MathTex (the videos still render).
#   (c) renders the scenes at 1080p30 (-qh --fps 30) in parallel, each with its own media dir under $MEDIA_DIR,
#       copies the final mp4s to presentation/manim/out/<Scene>.mp4, then renders the last frame of each scene
#       (-s) as a poster still, out/<Scene>.png.
#
# Knobs (environment variables):
#   MANIM_PREFIX  conda env prefix                 (default /fs/nexus-scratch/aryanvib/pylibs/manim)
#   CONDA_BIN     conda executable used to create it (default /fs/nexus-scratch/aryanvib/miniconda3/bin/conda)
#   MEDIA_DIR     Manim's scratch output + logs    (default /fs/nexus-scratch/aryanvib/manim_media/se2)
#   QUALITY       h (1080p) | m (720p) | l (480p)  (default h)
#   FPS           frame rate                       (default 30)
#   JOBS          scenes rendered in parallel      (default: half the allocated CPUs, at least 1)
#   SE2_NO_LATEX  1 = force the Text fallback for equations
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${MANIM_PREFIX:-/fs/nexus-scratch/aryanvib/pylibs/manim}"
CONDA_BIN="${CONDA_BIN:-/fs/nexus-scratch/aryanvib/miniconda3/bin/conda}"
MEDIA_DIR="${MEDIA_DIR:-/fs/nexus-scratch/aryanvib/manim_media/se2}"
OUT="$HERE/out"
LOGS="$MEDIA_DIR/logs"
QUALITY="${QUALITY:-h}"
FPS="${FPS:-30}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
JOBS="${JOBS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}"
# one Scene per deck slot (longest first), Journey is an extra
ALL_SCENES=(SE2Sphere TrajectoryMatrix TangentFlow FrameNetMean SpaceTimeST MeanCollapse ThreeLosses FrameNetPF Journey)
if [[ $# -gt 0 ]]; then SCENES=("$@"); else SCENES=("${ALL_SCENES[@]}"); fi

# ------------------------------------------------------------------------------------------------ 0. guards
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "render.sh: not inside a SLURM allocation. Run it on a compute node:" >&2
  echo "  srun --jobid=<job> --overlap -c 8 --mem=16G bash $HERE/render.sh" >&2
  exit 2
fi
case "$QUALITY" in h|m|l|p|k) ;; *) echo "render.sh: QUALITY must be h, m, l, p or k" >&2; exit 2 ;; esac

# keep every cache off the 2 GB home directory
export XDG_CACHE_HOME="/fs/nexus-scratch/aryanvib/cache"
export PIP_CACHE_DIR="/fs/nexus-scratch/aryanvib/cache/pip"
export CONDA_PKGS_DIRS="/fs/nexus-scratch/aryanvib/cache/conda_pkgs"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2
mkdir -p "$MEDIA_DIR" "$LOGS" "$OUT" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

# ------------------------------------------------------------------------------------------------ (a) Manim env
if [[ ! -x "$PREFIX/bin/manim" ]]; then
  case "$PREFIX" in
    /fs/nexus-scratch/aryanvib/pylibs/*) ;;
    *) echo "render.sh: refusing to create an env outside /fs/nexus-scratch/aryanvib/pylibs/ ($PREFIX)" >&2; exit 3 ;;
  esac
  if [[ -e "$PREFIX" ]]; then
    echo "render.sh: $PREFIX exists but has no bin/manim; remove it by hand and rerun" >&2
    exit 3
  fi
  [[ -x "$CONDA_BIN" ]] || { echo "render.sh: conda not found at $CONDA_BIN (set CONDA_BIN)" >&2; exit 3; }
  mkdir -p "$(dirname "$PREFIX")"
  echo "== (a) creating a new Manim env at $PREFIX (conda-forge only)"
  if ! "$CONDA_BIN" create -y -p "$PREFIX" --override-channels -c conda-forge \
        "python=3.11" "manim>=0.18.1,<0.20"; then
    echo "== conda-forge 'manim' failed; fallback: conda-forge python + cairo/pango/ffmpeg, Manim from pip" >&2
    rm -rf "$PREFIX"
    "$CONDA_BIN" create -y -p "$PREFIX" --override-channels -c conda-forge \
        "python=3.11" pip pkg-config cairo pango pycairo ffmpeg
    "$PREFIX/bin/python" -m pip install --no-user "manim>=0.18.1,<0.20"
  fi
fi
export PATH="$PREFIX/bin:$PATH"   # this script only: the env's ffmpeg / python first; latex stays /usr/bin
"$PREFIX/bin/python" -c "import manim, sys; print('== manim', manim.__version__, '| python', sys.version.split()[0])"

# ------------------------------------------------------------------------------------------------ (b) LaTeX
# The scenes use an article-class template (this TeX Live has no standalone.cls / preview.sty); test exactly that.
tex_ok=0
if command -v latex >/dev/null 2>&1 && command -v dvisvgm >/dev/null 2>&1; then
  T="$(mktemp -d "$MEDIA_DIR/texcheck.XXXXXX")"
  cat > "$T/check.tex" <<'EOF'
\documentclass[12pt]{article}
\usepackage{amsmath}
\usepackage{amssymb}
\pagestyle{empty}
\begin{document}
\begin{align*}
\mathcal{L}_{\text{sphere}} = \frac{1}{32}\sum_{k}\big\|\hat y_k - y_k\big\|^2, \quad
z \in \sqrt{L}\,\mathbb{S}^{L-1}, \quad \big\langle A_{ij}\big\rangle_{i<j}
\end{align*}
\end{document}
EOF
  if (cd "$T" && latex -interaction=batchmode -halt-on-error check.tex >/dev/null 2>&1 \
        && dvisvgm -n -v 0 -o check.svg check.dvi >/dev/null 2>&1) && [[ -s "$T/check.svg" ]]; then
    tex_ok=1
  fi
  rm -rf "$T"
fi
if [[ "$tex_ok" == 1 && "${SE2_NO_LATEX:-0}" != 1 ]]; then
  export SE2_NO_LATEX=0
  echo "== (b) LaTeX OK ($(command -v latex), $(command -v dvisvgm)): equations use MathTex"
else
  export SE2_NO_LATEX=1
  echo "== (b) WARNING: latex/dvisvgm unusable or disabled: equations fall back to plain Text" >&2
fi

# ------------------------------------------------------------------------------------------------ (c) render
STAMP="$MEDIA_DIR/.stamp.$$"
touch "$STAMP"
trap 'rm -f "$STAMP"' EXIT

newest() {  # newest file under $1 matching name pattern $2, written after $STAMP
  { find "$1" -type f -name "$2" -newer "$STAMP" -printf '%T@ %p\n' 2>/dev/null || true; } \
    | sort -n | tail -n 1 | cut -d' ' -f2-
}

render_one() {
  local scene="$1" media="$MEDIA_DIR/$1" log="$LOGS/$1.log" mp4 png
  rm -f "$LOGS/$scene.status" "$LOGS/$scene.still"
  # video
  if (cd "$HERE" && "$PREFIX/bin/manim" render "-q$QUALITY" --fps "$FPS" --media_dir "$media" \
        --progress_bar none --disable_caching se2_scenes.py "$scene") >"$log" 2>&1; then
    mp4="$(newest "$media/videos" "$scene.mp4")"
    if [[ -n "$mp4" ]]; then
      cp -f "$mp4" "$OUT/$scene.mp4"
      echo ok > "$LOGS/$scene.status"
      echo "   ok    $scene -> $OUT/$scene.mp4"
    else
      echo "   FAIL  $scene: Manim exited 0 but no new $scene.mp4 under $media/videos" >&2
      echo fail > "$LOGS/$scene.status"
    fi
  else
    echo "   FAIL  $scene (last lines of $log):" >&2
    tail -n 25 "$log" >&2 || true
    echo fail > "$LOGS/$scene.status"
    return 1
  fi
  # poster still: the last frame (-s skips the animations, so this is quick)
  if (cd "$HERE" && "$PREFIX/bin/manim" render "-q$QUALITY" -s --media_dir "$media" \
        --progress_bar none --disable_caching se2_scenes.py "$scene") >"$LOGS/$scene.still.log" 2>&1; then
    png="$(newest "$media/images" "${scene}*.png")"
    if [[ -n "$png" ]]; then
      cp -f "$png" "$OUT/$scene.png"
      echo ok > "$LOGS/$scene.still"
      echo "   ok    $scene -> $OUT/$scene.png"
      return 0
    fi
  fi
  echo "   WARN  $scene: no poster still (see $LOGS/$scene.still.log)" >&2
  echo fail > "$LOGS/$scene.still"
  return 0
}

echo "== (c) rendering ${#SCENES[@]} scene(s), $JOBS at a time, -q$QUALITY at ${FPS} fps; logs in $LOGS"
for s in "${SCENES[@]}"; do
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || true; done
  echo "   start $s"
  render_one "$s" &
done
wait || true

fails=0
nostill=0
for s in "${SCENES[@]}"; do
  if [[ "$(cat "$LOGS/$s.status" 2>/dev/null || echo fail)" != ok ]]; then fails=$((fails + 1)); fi
  if [[ "$(cat "$LOGS/$s.still" 2>/dev/null || echo fail)" != ok ]]; then nostill=$((nostill + 1)); fi
done
echo "== done: $(( ${#SCENES[@]} - fails ))/${#SCENES[@]} video(s), $(( ${#SCENES[@]} - nostill ))/${#SCENES[@]} still(s) in $OUT"
ls -la "$OUT" | sed 's/^/   /'
[[ "$fails" == 0 ]]
