#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

DRIVER="$1"
CONTROLLER="$2"
WORKER="$3"
OPENSSL="$4"
DIGEST="$5"

BASE="$(mktemp -d /tmp/bk-concurrent.XXXXXX)"

trap 'rm -rf -- "$BASE"' EXIT

for identity in 0 1; do

    bash /src/tests/make_supervisor_fixture.sh \
        "$CONTROLLER" "$WORKER" "$OPENSSL" "$DIGEST" \
        "$BASE/group-$identity"

done

# The certificate authorities must be independent.

test "$(
    "$OPENSSL" x509 \
        -in "$BASE/group-0/ca.pem" \
        -noout -fingerprint -sha256
)" != "$(
    "$OPENSSL" x509 \
        -in "$BASE/group-1/ca.pem" \
        -noout -fingerprint -sha256
)"

echo "Independent TLS trust fixtures: VERIFIED"

timeout --kill-after=10s 600 \
    "$DRIVER" \
    "$CONTROLLER" "$WORKER" \
    "$BASE/group-0" "$BASE/group-1" \
    "$DIGEST"
