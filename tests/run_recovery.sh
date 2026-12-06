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



make_leaf worker-3 \
    worker-004.test.brainkoala.invalid clientAuth 105

run_recovery() {

    local name="$1"
    local kill_identity="$2"
    local spare_memory="$3"

    local request session ready=""
    local controller_rc=0
    local controller_pid
    local worker_rc

    local ports=()
    local worker_pids=()
    local worker_results=()
    local budgets=(192 320 320 "$spare_memory")

    request="$("$OPENSSL" rand -hex 16)"
    session="$("$OPENSSL" rand -hex 16)"

    timeout --kill-after=5s 110 \
        "$CONTROLLER" \
        "$request" "$session" "$DIGEST" \
        2 24 RECOVER \
        < /inputs/case0.txt \
        > "/out/$name-controller.log" 2>&1 &

    controller_pid=$!
    pids=("$controller_pid")

    for attempt in $(seq 1 400); do

        ready="$(
            awk '/^PORTS / {
                print $2,$3,$4,$5; exit
            }' "/out/$name-controller.log"
        )"

        if [ -n "$ready" ]; then break; fi

        kill -0 "$controller_pid" 2>/dev/null || break
        sleep 0.05

    done

    test -n "$ready"

    read -r -a ports <<< "$ready"

    test "${#ports[@]}" -eq 4

    for identity in 0 1 2 3; do

        [[ "${ports[$identity]}" =~ ^[0-9]+$ ]]

        local policy="$FIXTURE/$name-policy-$identity"

        printf '1 %s 1 128 %s\n' \
            "${budgets[$identity]}" "$DIGEST" \
            > "$policy"

        "$WORKER" REGISTER \
            "$identity" "${ports[$identity]}" "$policy" \
            > "/out/$name-worker-$identity.log" 2>&1 &

        worker_pids+=("$!")
        pids+=("$!")

    done

    if [ "$kill_identity" != none ]; then

        for attempt in $(seq 1 1500); do

            if grep -q '^COMMITTED_TOKEN index=2 ' \
                "/out/$name-controller.log"
            then
                break
            fi

            kill -0 "$controller_pid" 2>/dev/null || break
            sleep 0.02

        done

        grep -q '^COMMITTED_TOKEN index=2 ' \
            "/out/$name-controller.log"

        kill -0 "${worker_pids[$kill_identity]}"

        echo "Deliberately disconnecting worker identity $kill_identity"

        kill -KILL "${worker_pids[$kill_identity]}"

    fi

    wait "$controller_pid" || controller_rc=$?

    for identity in 0 1 2 3; do

        worker_rc=0

        wait "${worker_pids[$identity]}" || worker_rc=$?

        worker_results+=("$worker_rc")

    done

    pids=()

    printf '%s\n' "$controller_rc" \
        > "/out/$name-controller.exit"

    printf '%s\n' "${worker_results[@]}" \
        > "/out/$name-workers.exit"

    echo
    echo "========== RECOVERY CASE: $name =========="

    cat "/out/$name-controller.log"

    for identity in 0 1 2 3; do
        cat "/out/$name-worker-$identity.log"
    done

    echo "Controller exit: $controller_rc"
    echo "Worker exits: ${worker_results[*]}"

    if [ "$name" = insufficient ]; then

        test "$controller_rc" -eq 1

        grep -Fxq \
            'FAIL: No compatible replacement capacity' \
            "/out/$name-controller.log"

        ! grep -q '^OUTPUT_IDS ' \
            "/out/$name-controller.log"

        ! grep -q '^LOCAL_ASSIGNMENT_ACCEPTED ' \
            "/out/$name-worker-3.log"

    else

        test "$controller_rc" -eq 0

        grep -Fxq \
            'DISTRIBUTED CHAT: PASSED' \
            "/out/$name-controller.log"

        grep -Fxq \
            'CONTROLLER_MEMORY_RELEASED: PASSED' \
            "/out/$name-controller.log"

        for identity in 0 1 2 3; do

            if [ "$identity" = "$kill_identity" ]; then

                test "${worker_results[$identity]}" -eq 137

            else

                test "${worker_results[$identity]}" -eq 0

            fi

        done

    fi

    echo "RECOVERY_CASE $name: PASSED"
}

run_recovery normal none 320

# Accepted primary placement:
# identity 1 -> stage 0
# identity 0 -> stage 1
# identity 2 -> stage 2

run_recovery replace-stage0 1 320
run_recovery replace-stage1 0 320
run_recovery replace-stage2 2 320

run_recovery insufficient 0 128

echo "REAL RECOVERY SCENARIOS: 5/5 PASSED"
