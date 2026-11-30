#!/usr/bin/env bash
# Index the Typer documentation (pinned release) and measure retrieval on a small labelled set.
#
#   examples/typer/run.sh [workdir]
#
# Needs network access once (to download the docs), then works offline with the default
# hashing embedder. Set EMBEDDER=sentence-transformers (with the matching extra installed)
# for dense embeddings.
set -euo pipefail

TYPER_VERSION="0.12.5"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$HERE/.work}"
EMBEDDER="${EMBEDDER:-hashing}"
DOCS="$WORK/typer-$TYPER_VERSION/docs/tutorial"

mkdir -p "$WORK"
if [ ! -d "$DOCS" ]; then
  curl -fsSL "https://codeload.github.com/fastapi/typer/tar.gz/refs/tags/$TYPER_VERSION" \
    | tar -xz -C "$WORK"
fi

# Fail early if a labelled document is missing from the downloaded release.
python3 - "$HERE/questions.jsonl" "$DOCS" <<'PY'
import json
import pathlib
import sys

docs = pathlib.Path(sys.argv[2])
missing = sorted(
    {
        rel
        for line in pathlib.Path(sys.argv[1]).read_text().splitlines()
        if line.strip()
        for rel in json.loads(line)["relevant"]
        if not (docs / rel).exists()
    }
)
if missing:
    sys.exit(f"labelled documents not found under {docs}: {missing}")
PY

INDEX="$WORK/index"
docsage ingest "$DOCS" --home "$INDEX" --embedder "$EMBEDDER" --prune
docsage stats --home "$INDEX" --embedder "$EMBEDDER"
docsage eval "$HERE/questions.jsonl" --home "$INDEX" --embedder "$EMBEDDER" --k 5
