#!/usr/bin/env bash
# SA-0173 — variant battery integrity check (rc + artifacts) for all three.
set -uo pipefail
for d in "$HOME"/sa0173-work/bigm-base/*/ "$HOME"/sa0173-work/bigm-pipe3/*/ "$HOME"/sa0173-work/bigm-pipeL/*/; do
    echo "== $d"
    awk -F'\t' '{c[$4]++} END {for (k in c) print "  rc=" k ": " c[k]}' "$d/manifest.tsv"
    if diff -q "$d/artifacts_pre.md5" "$d/artifacts_post.md5" > /dev/null; then
        echo "  artifacts pre==post: OK"
    else
        echo "  artifacts pre!=post: !!"
    fi
done
echo "== chain console =="
cat "$HOME/sa0173-work/chain-console.log" 2>/dev/null
grep -h COMPLETE "$HOME"/sa0173-work/bigm-*-console.log 2>/dev/null
