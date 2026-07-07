#!/usr/bin/env bash
# Pre-submission wording check — fail if stale claims appear in paper-facing files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PATTERNS=(
  'beam-only oracle'
  'PCA floor'
  'deep beats'
  'E1 beams miss'
  'wrong beams'
  '13\.6%'
  '1\.1039'
  '1\.1447'
  '1\.0303'
  '0\.8665'
  '0\.1358'
)

# Paper-facing paths only (exclude internal code comments where negation is intentional).
PATHS=(
  paper/
  README.md
  docs/PROJECT_REPORT.md
)

FAIL=0
for pat in "${PATTERNS[@]}"; do
  if rg -ni --glob '!*.pyc' "$pat" "${PATHS[@]}" 2>/dev/null; then
    echo "FAIL: matched stale pattern: $pat"
    FAIL=1
  fi
done

# Allowed negations — warn-only for 'beam-only' without 'oracle'
if rg -ni 'beam-only' paper/ README.md docs/PROJECT_REPORT.md 2>/dev/null \
  | rg -vi 'not a beam-only|beam-only effect|beam-only failure|beam-only-clean|legacy alias'; then
  echo "WARN: review 'beam-only' hits above (negations are OK)"
fi

if [[ "$FAIL" -eq 0 ]]; then
  echo "PASS: no stale submission phrases in paper-facing docs."
else
  exit 1
fi

echo "=== Provenance table fit_id check ==="
PROV="paper/generated/table_checkpoint_provenance.tex"
if [[ -f "$PROV" ]]; then
  STALE=0
  while IFS= read -r fid; do
    [[ -z "$fid" ]] && continue
    if ! ls configs/environments/ 2>/dev/null | grep -q "$fid"; then
      echo "STALE fit_id in provenance table: $fid"
      STALE=1
    fi
  done < <(grep -oE 'e[0-9]_[a-z0-9_]+' "$PROV" | sort -u)
  if [[ "$STALE" -ne 0 ]]; then
    exit 1
  fi
  echo "PASS: provenance fit_id strings match configs/environments/."
fi
