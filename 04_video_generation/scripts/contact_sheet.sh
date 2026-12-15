#!/usr/bin/env bash
# contact_sheet.sh <in.mp4> <out.jpg> [every_n_frames=8] [rows=5] : stack every n-th frame vertically (half size)
source /fs/nexus-scratch/aryanvib/miniconda3/etc/profile.d/conda.sh; source _setup/env.sh
ffmpeg -v error -y -i "$1" -vf "select=not(mod(n\,${3:-8})),scale=iw/2:-1,tile=1x${4:-5}" -frames:v 1 "$2"
