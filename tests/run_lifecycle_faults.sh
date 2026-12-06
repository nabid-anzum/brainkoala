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


run_fault() {

    local mode="$1"
    local request session ready=""
    local policy="$FIXTURE/policy-$mode.txt"
    local barrier="$FIXTURE/barrier-$mode"
    local controller_pid worker_pid
    local controller_rc=0 worker_rc=0

    printf '1 320 1 128 %s\n' "$DIGEST" > "$policy"

    request="$("$OPENSSL" rand -hex 16)"
    session="$("$OPENSSL" rand -hex 16)"

    timeout --kill-after=5s 55 \
        "$CONTROLLER" "$mode" "$request" \
        "$session" "$DIGEST" "$barrier" \
        > "/out/$mode-controller.log" 2>&1 &

    controller_pid=$!
    pids=("$controller_pid")

    for attempt in $(seq 1 400); do

        ready="$(
            awk '/^PORT / {print $2; exit}' \
                "/out/$mode-controller.log"
        )"

        if [ -n "$ready" ]; then break; fi

        kill -0 "$controller_pid" 2>/dev/null || break
        sleep 0.05

    done

    test -n "$ready"
    [[ "$ready" =~ ^[0-9]+$ ]]

    # Direct child process, not a timeout wrapper.
    # This allows an exact worker-disconnect test.

    "$WORKER" REGISTER 0 "$ready" "$policy" \
        > "/out/$mode-worker.log" 2>&1 &

    worker_pid=$!
    pids+=("$worker_pid")

    case "$mode" in

        withdraw|reduce|worker_disconnect)

            for attempt in $(seq 1 400); do

                if grep -Fxq \
                    'FAULT_READY' \
                    "/out/$mode-controller.log"
                then
                    break
                fi

                kill -0 "$controller_pid" 2>/dev/null || break
                sleep 0.05

            done

            grep -Fxq \
                'FAULT_READY' \
                "/out/$mode-controller.log"

            case "$mode" in

                withdraw)
                    printf '0 320 1 128 %s\n' "$DIGEST" \
                        > "$policy.new"
                    mv -- "$policy.new" "$policy"
                    ;;

                reduce)
                    printf '1 256 1 128 %s\n' "$DIGEST" \
                        > "$policy.new"
                    mv -- "$policy.new" "$policy"
                    ;;

                worker_disconnect)
                    kill -KILL "$worker_pid"
                    ;;

            esac

            : > "$barrier"

            ;;

    esac

    wait "$controller_pid" || controller_rc=$?
    wait "$worker_pid" || worker_rc=$?

    pids=()

    echo "========== LIFECYCLE CASE: $mode =========="

    cat "/out/$mode-controller.log"
    cat "/out/$mode-worker.log"

    echo "Controller exit: $controller_rc"
    echo "Worker exit: $worker_rc"

    test "$controller_rc" -eq 0

    grep -Fxq \
        "LIFECYCLE_SCENARIO $mode: PASSED" \
        "/out/$mode-controller.log"

    grep -Fxq \
        'FIRST_REAL_BATCH: PASSED' \
        "/out/$mode-controller.log"

    test "$(
        grep -c '^EXEC stage=0 ' "/out/$mode-worker.log"
    )" -eq 1

    case "$mode" in

        extend)

            test "$worker_rc" -eq 0

            grep -Fxq \
                'EXECUTION_AFTER_ORIGINAL_EXPIRY: PASSED' \
                "/out/$mode-controller.log"

            grep -Fxq \
                'RELEASED stage=0 bytes=0' \
                "/out/$mode-worker.log"

            ;;

        worker_disconnect)

            test "$worker_rc" -eq 137

            ;;

        *)

            test "$worker_rc" -eq 1

            grep -Fxq \
                'LIVE_ABORT stage=0 position=1 bytes=0' \
                "/out/$mode-worker.log"

            case "$mode" in

                stale)
                    grep -Fxq \
                        'FAIL: Stale renewal epoch' \
                        "/out/$mode-worker.log"
                    ;;

                replay)
                    grep -Fxq \
                        'FAIL: Unexpected renewal binding or position' \
                        "/out/$mode-worker.log"
                    ;;

                withdraw|reduce)
                    grep -Fxq \
                        'FAIL: Local resource consent withdrawn or reduced' \
                        "/out/$mode-worker.log"
                    ;;

                expire)
                    grep -Fxq \
                        'LIVE_LEASE_EXPIRED stage=0' \
                        "/out/$mode-worker.log"
                    ;;

            esac

            ;;

    esac

    echo "Fault scenario $mode: VERIFIED"
}

for mode in \
    extend stale replay withdraw reduce expire \
    controller_disconnect worker_disconnect
do
    run_fault "$mode"
done

echo "REAL WORKER LIFECYCLE SCENARIOS: 8/8 PASSED"
