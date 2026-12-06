#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

CONTROLLER="$1"
WORKER="$2"
OPENSSL="$3"
DIGEST="$4"
NEGATIVE="$5"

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

    request="$("$OPENSSL" rand -hex 16)"
    session="$("$OPENSSL" rand -hex 16)"

    timeout --kill-after=5s 110 \
        "$CONTROLLER" \
        "$request" "$session" "$DIGEST" 2 "$maximum" REGISTER \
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
            REGISTER "$stage" "${ports[$stage]}" \
            "/policies/worker-$stage.txt" \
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

echo "REGISTERED DISTRIBUTED CHAT CASES: PASSED"

request="$("$OPENSSL" rand -hex 16)"
session="$("$OPENSSL" rand -hex 16)"

timeout --kill-after=5s 45 \
    "$NEGATIVE" "$request" "$session" "$DIGEST" \
    > /out/negative-controller.log 2>&1 &

negative_pid=$!
pids=("$negative_pid")

ready=""

for attempt in $(seq 1 200); do

    ready="$(
        awk '/^PORT / {print $2; exit}' \
            /out/negative-controller.log
    )"

    if [ -n "$ready" ]; then
        break
    fi

    kill -0 "$negative_pid" 2>/dev/null || break

    sleep 0.05

done

test -n "$ready"
[[ "$ready" =~ ^[0-9]+$ ]]

timeout --kill-after=5s 45 \
    "$WORKER" REGISTER 0 "$ready" \
    /policies/worker-0.txt \
    > /out/negative-worker.log 2>&1 &

worker_pid=$!
pids+=("$worker_pid")

controller_rc=0
worker_rc=0

wait "$negative_pid" || controller_rc=$?
wait "$worker_pid" || worker_rc=$?

pids=()

cat /out/negative-controller.log
cat /out/negative-worker.log

test "$controller_rc" -eq 0
test "$worker_rc" -eq 1

grep -Fxq \
    'EXCESSIVE_ASSIGNMENT_REJECTED: PASSED' \
    /out/negative-controller.log

grep -Fxq \
    'FAIL: Assignment exceeds local resource consent' \
    /out/negative-worker.log

! grep -Eq \
    'LOCAL_ASSIGNMENT_ACCEPTED|^READY |^EXEC ' \
    /out/negative-worker.log

echo "Worker rejected grant before model loading: VERIFIED"
echo "REGISTERED CHAT AND RESOURCE CONSENT: PASSED"
