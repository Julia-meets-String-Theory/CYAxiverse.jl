#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
file=standardmodel2018.dat
digest=a4bf5f18dacb084a00e7202a29c689b4ae385950cfeb00be69c98aeb30e8014b
verify() {
    if command -v sha256sum >/dev/null; then
        printf '%s  %s\n' "$digest" "$1" | sha256sum -c -
    else
        printf '%s  %s\n' "$digest" "$1" | shasum -a 256 -c -
    fi
}
if [[ -e "$file" ]]; then
    verify "$file"
    exit
fi
tmpfile=$(mktemp "./$file.XXXXXXXX")
trap 'rm -f "$tmpfile"' EXIT
curl --fail --silent --show-error --location --proto '=https' --output "$tmpfile" \
    "https://arxiv.org/src/1803.01038v2/anc/$file"
verify "$tmpfile"
mv "$tmpfile" "$file"
