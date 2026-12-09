#!/usr/bin/env bash
# Download TinyShakespeare (~1.1 MB, 40k lines of Shakespeare).
set -euo pipefail
cd "$(dirname "$0")"
curl -sSfL -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
echo "wrote data/input.txt ($(wc -c < input.txt) bytes)"
