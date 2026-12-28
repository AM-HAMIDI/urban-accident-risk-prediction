#!/bin/sh
# Builds every PDF of doc/ from its LaTeX source, four at a time. Needs latexmk and pdflatex.
cd "$(dirname "$0")" || exit 1
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
export tmp
ls *.tex layers/*.tex | grep -v '^style.tex$' | xargs -P 4 -I{} sh -c '
  name=$(basename {} .tex); dir=$(dirname {})
  cd "$dir" && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$tmp/$name" "$name.tex" >"$tmp/$name.out" 2>&1 \
    || { echo "FAILED $name"; grep -a -A3 "^!" "$tmp/$name.out" | head; exit 1; }
  over=$(grep -ac "Overfull .hbox" "$tmp/$name/$name.log"); undef=$(grep -ac "undefined" "$tmp/$name/$name.log")
  [ "$dir" = . ] && out=.. || out=../../layers
  mv "$tmp/$name/$name.pdf" "$out/" && echo "ok $name (overfull lines: $over, undefined: $undef)"'
