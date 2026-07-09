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

echo "=== Architecture / author consistency ==="
if rg -ni 'cnn autoencoder' paper/main.tex 2>/dev/null; then
  echo "FAIL: 'cnn autoencoder' in paper/main.tex"
  FAIL=1
fi

# CsiNet name only in Related work (bib keys like wen2018csinet are OK elsewhere).
if awk '/^\\section\{Related work\}/,/^\\section\{System and representation\}/ {next} {print}' paper/main.tex \
  | rg 'CsiNet' 2>/dev/null; then
  echo "FAIL: CsiNet mention outside Related work in paper/main.tex"
  FAIL=1
fi

if rg -ni 'per-user autoencoder' paper/main.tex docs/PROJECT_REPORT.md 2>/dev/null; then
  echo "FAIL: 'per-user autoencoder' in paper/docs"
  FAIL=1
fi

if rg -ni 'author one|university\.edu' paper/main.tex 2>/dev/null; then
  echo "FAIL: placeholder author block in paper/main.tex"
  FAIL=1
fi

# fit_env: at most one documentation hit in paper + docs combined.
FIT_ENV_N=$(rg -n 'fit_env' paper/ docs/PROJECT_REPORT.md 2>/dev/null | wc -l | tr -d ' ')
if [[ "${FIT_ENV_N}" -gt 1 ]]; then
  echo "FAIL: fit_env documented more than once in paper/docs (found ${FIT_ENV_N})"
  rg -n 'fit_env' paper/ docs/PROJECT_REPORT.md 2>/dev/null || true
  FAIL=1
fi

# Submission paths must not escape the paper directory.
if rg -n '\.\./results/' paper/main.tex 2>/dev/null; then
  echo "FAIL: paper/main.tex still references ../results/ (use figures/...)"
  FAIL=1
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
