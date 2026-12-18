#!/bin/bash
# Download every file in a scene catalog from the HiRISE PDS, 3 at a time.
# Usage: benchmarks/download_scenes.sh benchmarks/catalog.json scenes/
# Finished files get a .ok marker, so the script can be re-run to resume.
set -euo pipefail
catalog=$(realpath "$1")
out=${2:-scenes}
mkdir -p "$out" && cd "$out"
python3 - "$catalog" <<'P' > urls.txt
import json, sys
seen = set()
for obs, files in json.load(open(sys.argv[1])).items():
    for key in ("ortho_lbl", "rdr_lbl", "dem", "ortho"):
        if files[key] not in seen:
            seen.add(files[key])
            print(obs, files[key])
P
xargs -P 3 -n 2 sh -c 'mkdir -p "$0"; f="$0/$(basename "$1")"; [ -f "$f.ok" ] || (curl -sf --retry 5 --retry-delay 5 -o "$f" "$1" && touch "$f.ok")' < urls.txt
echo "all files downloaded to $out"
