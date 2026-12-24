#!/usr/bin/env bash
# Copies the code, and what steps 1 to 4 of make.sh have made in build/ (textures, geometry, lights, the bake, tone curve, skymap), to /content/cat on a Colab session.  usage: push.sh SESSION
set -euo pipefail
cd "$(dirname "$0")/.."; S=$1; . colab/ssh.sh
rsync -a --exclude __pycache__ --include='/src/***' --include='/colab/***' --include=/make.sh --include=/build/ --include='/build/tex/***' --include='/build/geo/***' --include='/build/*.npz' --include=/build/cues.json --exclude='*' -e "$SSH" ./ "root@$S:/content/cat/"
remote 'du -sh /content/cat'
