#!/usr/bin/env zsh
# Full, unlimited GitHub scan into ./output (resumable: re-running skips repositories already processed).
# Usage: scripts/full_scan.sh [extra github2kg args, e.g. --provider ollama --model qwen3:14b]
set -u
cd "${0:A:h}/.."
source ~/.zshrc >/dev/null 2>&1          # loads GITHUB_READ_TOKEN (never printed)
if [[ -z "${GITHUB_READ_TOKEN:-}${GITHUB_TOKEN:-}${GH_TOKEN:-}" ]]; then
  echo "no GitHub token in the environment (GITHUB_READ_TOKEN / GITHUB_TOKEN / GH_TOKEN)" >&2; exit 1
fi
mkdir -p output
echo "scan started $(date -u +%FT%TZ)" >> output/scan.log
provider="${GITHUB2KG_PROVIDER:-host}"
extra=()
[[ "$provider" == host ]] && extra=(--prefilter 0)   # host mode: Claude reads every candidate's description + README
# --keep-snapshots: kept through a later `github2kg ingest` too, so `github2kg reread` can add another
# LLM's reading without harvesting again
.venv/bin/github2kg scan --store output --max 1000 --provider "$provider" --keep-snapshots "${extra[@]}" "$@" >> output/scan.log 2>&1
code=$?
echo "scan ended $(date -u +%FT%TZ) exit=$code" >> output/scan.log
if [[ "$provider" == host ]]; then
  echo "harvest done; bundles waiting for readings: $(.venv/bin/github2kg pending --store output | wc -l)" >> output/scan.log
else
  .venv/bin/github2kg validate --store output >> output/scan.log 2>&1
fi
.venv/bin/github2kg status --store output > output/status.txt 2>&1
exit $code
