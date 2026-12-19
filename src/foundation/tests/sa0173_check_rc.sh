#!/usr/bin/env bash
# SA-0173 — manifest rc integrity check (avoid PowerShell $ escaping).
set -uo pipefail
for d in "$HOME"/sa0173-work/bigm-base/*/; do
    echo "== $d"
    awk -F'\t' '{c[$4]++} END {for (k in c) print "  rc=" k ": " c[k]}' "$d/manifest.tsv"
    diff "$d/artifacts_pre.md5" "$d/artifacts_post.md5" > /dev/null && echo "  artifacts pre==post: OK" || echo "  artifacts pre!=post: !! "
done
