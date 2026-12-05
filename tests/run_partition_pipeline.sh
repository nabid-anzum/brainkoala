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
test ! -e /out/normal.f32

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

run_case() {

    local mode="$1"
    local request session
    local ready=""
    local controller_rc
    local worker_rc

    local budgets=(320 192 320)

    local worker_pids=()
    local worker_results=()

    request="$("$OPENSSL" rand -hex 16)"
    session="$("$OPENSSL" rand -hex 16)"

    timeout --kill-after=5s 110 \
        "$CONTROLLER" \
        "$mode" "$request" "$session" "$DIGEST" 2 \
        > "/out/$mode-controller.log" 2>&1 &

    local controller_pid=$!

    pids=("$controller_pid")

    for attempt in $(seq 1 200); do

        ready="$(
            awk '/^PORTS / {print; exit}' \
                "/out/$mode-controller.log"
        )"

        if [ -n "$ready" ]; then
            break
        fi

        kill -0 "$controller_pid" 2>/dev/null || break

        sleep 0.05

    done

    test -n "$ready"

    local tag p0 p1 p2 extra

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
            "${budgets[$stage]}" YES \
            > "/out/$mode-worker-$stage.log" 2>&1 &

        worker_pids+=("$!")
        pids+=("$!")

    done

    if wait "$controller_pid"; then
        controller_rc=0
    else
        controller_rc=$?
    fi

    if [ "$mode" = normal ]; then
        if [ "$controller_rc" -ne 0 ]; then
            cat "/out/$mode-controller.log"
            return 1
        fi
    else
        if [ "$controller_rc" -ne 42 ]; then
            cat "/out/$mode-controller.log"
            return 1
        fi
    fi

    for stage in 0 1 2; do

        if wait "${worker_pids[$stage]}"; then
            worker_rc=0
        else
            worker_rc=$?
        fi

        worker_results+=("$worker_rc")

    done

    pids=()

    echo "========== CASE: $mode =========="

    cat "/out/$mode-controller.log"

    for stage in 0 1 2; do

        cat "/out/$mode-worker-$stage.log"

        echo "Worker $stage exit status: ${worker_results[$stage]}"

    done

    if [ "$mode" = normal ]; then

        test "${worker_results[*]}" = "0 0 0"

        grep -Fxq \
            'THREE-PROCESS PIPELINE: PASSED' \
            "/out/$mode-controller.log"

        test "$(stat -c '%s' /out/normal.f32)" \
            -eq 1572864

    else

        test "${worker_results[*]}" = "1 1 1"

        grep -Fxq \
            'STALE EPOCH REJECTED: PASSED' \
            "/out/$mode-controller.log"

        grep -Fxq \
            'FAIL: Stale assignment epoch' \
            "/out/$mode-worker-1.log"

        test ! -e /out/stale.f32

    fi

}

run_case normal

before="$(sha256sum /out/normal.f32)"

run_case stale

test "$before" = "$(sha256sum /out/normal.f32)"

echo "Fault run did not alter accepted output: VERIFIED"
echo "PRIVATE MULTI-PROCESS EXECUTION: PASSED"
