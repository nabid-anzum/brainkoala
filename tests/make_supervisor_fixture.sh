#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

CONTROLLER="$1"
WORKER="$2"
OPENSSL="$3"
DIGEST="$4"

test -x "$CONTROLLER"
test -x "$WORKER"
test -x "$OPENSSL"
test -w /out

FIXTURE="$5"
mkdir -m 0700 -- "$FIXTURE"

pids=()

cleanup() {
    rc=$?
    set +e

    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done

    rm -rf -- "$FIXTURE"

    exit "$rc"
}

trap cleanup EXIT

cd "$FIXTURE"

"$OPENSSL" req \
    -new -x509 \
    -newkey rsa:2048 \
    -noenc \
    -sha256 \
    -days 1 \
    -subj "/CN=BrainKoala private test CA" \
    -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -keyout ca.key \
    -out ca.pem \
    2>/dev/null

make_leaf() {

    local name="$1"
    local dns="$2"
    local usage="$3"
    local serial="$4"

    "$OPENSSL" req \
        -new \
        -newkey rsa:2048 \
        -noenc \
        -subj "/CN=$dns" \
        -keyout "$name.key" \
        -out "$name.csr" \
        2>/dev/null

    printf '%s\n' \
        "basicConstraints=critical,CA:FALSE" \
        "keyUsage=critical,digitalSignature" \
        "extendedKeyUsage=$usage" \
        "subjectAltName=DNS:$dns" \
        > "$name.ext"

    "$OPENSSL" x509 \
        -req \
        -in "$name.csr" \
        -CA ca.pem \
        -CAkey ca.key \
        -set_serial "$serial" \
        -days 1 \
        -sha256 \
        -extfile "$name.ext" \
        -out "$name.pem"
}

make_leaf controller \
    controller.test.brainkoala.invalid serverAuth 101

for stage in 0 1 2; do

    name="$(printf 'worker-%03d.test.brainkoala.invalid' "$((stage+1))")"

    make_leaf \
        "worker-$stage" "$name" clientAuth "$((102+stage))"

done



make_leaf worker-3 \
    worker-004.test.brainkoala.invalid clientAuth 105


# Ownership of this disposable fixture is transferred
# to the outer private acceptance runner.
trap - EXIT
