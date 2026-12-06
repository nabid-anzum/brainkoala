#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

DRIVER="$1"
WORKER="$2"
OPENSSL="$3"
DIGEST="$4"
ROSTER="$5"
SCENARIO="$6"

BASE="$(mktemp -d /tmp/bk-resident-recovery.XXXXXX)"

trap 'rm -rf -- "$BASE"' EXIT

test -w /out
test -r /model/model.safetensors
test -r /model/config.json

bash /src/tests/make_supervisor_fixture.sh \
    "$DRIVER" "$WORKER" "$OPENSSL" "$DIGEST" \
    "$BASE/keys"

timeout --kill-after=5s 240 \
    "$DRIVER" "$WORKER" "$BASE/keys" \
    "$ROSTER" "$DIGEST" /out "$SCENARIO"
