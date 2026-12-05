#!/usr/bin/env bash

set -Eeuo pipefail
umask 077

EXE="$1"
OPENSSL="$2"

test -x "$EXE"
test -x "$OPENSSL"

FIXTURE="$(mktemp -d /tmp/bk-transport.XXXXXX)"

trap 'rm -rf -- "$FIXTURE"' EXIT

cd "$FIXTURE"

make_ca() {
    local name="$1"

    "$OPENSSL" req \
        -new -x509 \
        -newkey rsa:2048 \
        -noenc \
        -sha256 \
        -days 1 \
        -subj "/CN=$name" \
        -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
        -addext "keyUsage=critical,keyCertSign,cRLSign" \
        -keyout "$name.key" \
        -out "$name.pem" \
        2>/dev/null
}

make_leaf() {
    local name="$1"
    local issuer="$2"
    local dns="$3"
    local usage="$4"
    local serial="$5"

    "$OPENSSL" req \
        -new \
        -newkey rsa:2048 \
        -noenc \
        -sha256 \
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
        -CA "$issuer.pem" \
        -CAkey "$issuer.key" \
        -set_serial "$serial" \
        -days 1 \
        -sha256 \
        -extfile "$name.ext" \
        -out "$name.pem"
}

make_ca ca
make_ca rogue-ca

make_leaf \
    controller ca \
    controller.test.brainkoala.invalid \
    serverAuth 101

make_leaf \
    worker ca \
    worker-001.test.brainkoala.invalid \
    clientAuth 102

make_leaf \
    rogue-worker rogue-ca \
    worker-001.test.brainkoala.invalid \
    clientAuth 103

"$EXE"
