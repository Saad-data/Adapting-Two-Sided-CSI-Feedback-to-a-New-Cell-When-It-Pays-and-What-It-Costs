#!/usr/bin/env bash
# Verify paper inputs exist and table labels/refs align (Phase 1.2–1.3).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER="$ROOT/paper"
MAIN="$PAPER/main.tex"
GEN="$PAPER/generated"
FAIL=0

cd "$PAPER"

echo "=== 1.2 Generated TeX inputs ==="
grep -oE 'generated/[a-zA-Z0-9_]+\.tex' "$MAIN" | sort -u | while read -r f; do
  if [[ -f "$f" ]]; then
    echo "OK  $f"
  else
    echo "MISSING  $f"
    FAIL=1
  fi
done

echo "=== 1.2 Figure PDFs ==="
grep -oE 'figures/[a-zA-Z0-9_]+\.pdf' "$MAIN" | sort -u | while read -r f; do
  if [[ -f "$f" ]]; then
    echo "OK  $f"
  else
    echo "MISSING  $f  (run scripts/build_paper_results.sh to sync paper/figures/)"
    FAIL=1
  fi
done

echo "=== 1.3 Table refs in main.tex ==="
REFS=$(grep -oE '\\ref\{tab:[a-z_]+\}' "$MAIN" | sed 's/\\ref{\(.*\)}/\1/' | sort -u)
LABELS=$(grep -rhE '\\label\{tab:[a-z_]+\}' "$GEN"/*.tex 2>/dev/null | sed 's/.*\\label{\([^}]*\)}.*/\1/' | sort -u)

echo "$REFS"
echo "--- labels in generated/*.tex ---"
echo "$LABELS"

while IFS= read -r ref; do
  [[ -z "$ref" ]] && continue
  if ! echo "$LABELS" | grep -qx "$ref"; then
    echo "FAIL: \\ref{$ref} has no matching \\label in generated/*.tex"
    FAIL=1
  fi
done <<< "$REFS"

echo "=== 1.3 Factorial table bootstrap CI ==="
FAC="$GEN/table_factorial_transfer_r128.tex"
if [[ ! -f "$FAC" ]]; then
  echo "MISSING  $FAC"
  FAIL=1
elif ! grep -q '\\label{tab:factorial_transfer}' "$FAC"; then
  echo "FAIL: $FAC missing \\label{tab:factorial_transfer}"
  FAIL=1
elif ! grep -qE '\[[0-9]+\.[0-9]+, [0-9]+\.[0-9]+\]' "$FAC"; then
  echo "FAIL: $FAC missing bracketed bootstrap CI in NMSE cells"
  FAIL=1
else
  echo "OK  factorial table label + bootstrap CI brackets"
fi

if [[ "$FAIL" -ne 0 ]]; then
  echo "VERIFY FAILED"
  exit 1
fi

echo "PASS: paper artifacts and table labels verified."

if command -v pdflatex >/dev/null 2>&1; then
  echo "=== 1.4 Two-pass pdflatex ==="
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  LOG=main.log
elif command -v tectonic >/dev/null 2>&1; then
  echo "=== 1.4 Tectonic compile (pdflatex not in PATH) ==="
  tectonic -X compile --keep-logs main.tex >/dev/null
  LOG=main.log
else
  echo "SKIP 1.4: no pdflatex or tectonic in PATH — run locally:"
  echo "  cd paper && pdflatex main.tex && pdflatex main.tex"
  echo "  grep -nE 'Reference.*undefined| \\\\?\\\\? ' main.log"
  exit 0
fi

if grep -nE 'Reference.*undefined|Citation.*undefined|LaTeX Warning:.*ref.*undefined| \?\? ' "$LOG"; then
  echo "FAIL: undefined references in $LOG"
  exit 1
fi
echo "PASS: build complete, no undefined references in $LOG."
