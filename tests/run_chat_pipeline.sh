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

FIXTURE="$(mktemp -d /tmp/bk-pipeline.XXXXXX)"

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


run_chat() {

    local name="$1"
    local maximum="$2"

    local request session ready=""
    local tag p0 p1 p2 extra
    local controller_pid

    local worker_pids=()
    local budgets=(320 192 320)

    request="$("$OPENSSL" rand -hex 16)"
    session="$("$OPENSSL" rand -hex 16)"

    timeout --kill-after=5s 110 \
        "$CONTROLLER" \
        "$request" "$session" "$DIGEST" 2 "$maximum" \
        < "/inputs/$name.txt" \
        > "/out/$name-controller.log" 2>&1 &

    controller_pid=$!

    pids=("$controller_pid")

    for attempt in $(seq 1 400); do

        ready="$(
            awk '/^PORTS / {print; exit}' \
                "/out/$name-controller.log"
        )"

        if [ -n "$ready" ]; then
            break
        fi

        kill -0 "$controller_pid" 2>/dev/null || break

        sleep 0.05

    done

    if [ -z "$ready" ]; then
        cat "/out/$name-controller.log"
        return 1
    fi

    read -r tag p0 p1 p2 extra <<< "$ready"

    test "$tag" = PORTS
    test -z "$extra"

    local ports=("$p0" "$p1" "$p2")

    for stage in 0 1 2; do

        [[ "${ports[$stage]}" =~ ^[0-9]+$ ]]

        timeout --kill-after=5s 110 \
            "$WORKER" \
            "$stage" "${ports[$stage]}" \
            "$request" "$session" "$DIGEST" 2 \
            "${budgets[$stage]}" YES CHAT \
            > "/out/$name-worker-$stage.log" 2>&1 &

        worker_pids+=("$!")
        pids+=("$!")

    done

    local failed=0

    if ! wait "$controller_pid"; then
        failed=1
    fi

    for pid in "${worker_pids[@]}"; do

        if ! wait "$pid"; then
            failed=1
        fi

    done

    pids=()

    echo "========== CHAT CASE: $name =========="

    cat "/out/$name-controller.log"

    for stage in 0 1 2; do
        cat "/out/$name-worker-$stage.log"
    done

    test "$failed" -eq 0

    grep -Fxq \
        'DISTRIBUTED CHAT: PASSED' \
        "/out/$name-controller.log"

}

run_chat case0 24
run_chat case1 24
run_chat limit 1

reject_prompt() {

    local name="$1"
    local request session rc=0

    request="$("$OPENSSL" rand -hex 16)"
    session="$("$OPENSSL" rand -hex 16)"

    timeout 20 \
        "$CONTROLLER" \
        "$request" "$session" "$DIGEST" 2 24 \
        < "/inputs/$name.txt" \
        > "/out/$name-controller.log" 2>&1 || rc=$?

    test "$rc" -eq 1

    ! grep -q '^PORTS ' "/out/$name-controller.log"
    ! grep -q '^OUTPUT_IDS ' "/out/$name-controller.log"

    cat "/out/$name-controller.log"

    echo "Rejected $name before opening listeners: PASSED"
}

reject_prompt invalid
reject_prompt oversize

grep -Fq \
    'Reserved marker in chat content' \
    /out/invalid-controller.log

grep -Fq \
    'Prompt line exceeds byte limit' \
    /out/oversize-controller.log

echo "PRIVATE DISTRIBUTED CHAT RUNNER: PASSED"
