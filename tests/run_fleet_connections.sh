#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

DRIVER="$1"
WORKER="$2"
FAULT_WORKER="$3"
OPENSSL="$4"
DIGEST="$5"
ROSTER="$6"
OUTPUT="$7"

BASE="$(mktemp -d /tmp/bk-fleet.XXXXXX)"

trap 'rm -rf -- "$BASE"' EXIT

bash /src/tests/make_supervisor_fixture.sh \
    "$DRIVER" "$WORKER" "$OPENSSL" "$DIGEST" \
    "$BASE/keys"

timeout --kill-after=5s 90 \
    "$DRIVER" \
    "$WORKER" \
    "$FAULT_WORKER" \
    "$BASE/keys" \
    "$ROSTER" \
    "$DIGEST" \
    "$OUTPUT"
