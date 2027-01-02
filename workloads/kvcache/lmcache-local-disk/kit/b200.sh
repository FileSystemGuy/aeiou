#!/bin/sh
# Brief item 99's runs on a B200 node, hands-off (B200.md): Llama-4-Scout in FP8 at TP 8 on vLLM with LMCache's
# multi-process server, the KV case's sessions sent to it (b200_load.py), every engine run traced with eBPF.
#
#   sh b200.sh check        the node, the tools, the settings, and a capture of `true`; nothing else starts until it passes
#   sh b200.sh all          every phase in turn, each skipped when done, the results packed after each
#   sh b200.sh PHASE        one phase: corpus, compute, floor-SEED, floor-corpus-1, floor-g4-1, suite
#   sh b200.sh status       what is done, failed, and skipped, and the time used
#   sh b200.sh pack         the results (small) and the traces (large) as two tarballs under OUT/pack/
#   sh b200.sh stop         end a running b200.sh, its phase, and the engine (by their recorded process ids)
#   sh b200.sh plan         what `all` would run, nothing run (DRY=1)
#
# Settings, from the environment, else from the file B200_ENV (default ./b200.env), shell assignments, else the default:
#   G3_DIR    a directory on the node's local NVMe, G3 (required); the script writes only under G3_DIR/aeiou-b200-*
#   G4_DIR    a directory on the shared file system, G4 (required); the script writes only under G4_DIR/aeiou-b200-*
#   OUT       the results, on a local disk outside G3_DIR and G4_DIR (default $HOME/aeiou-b200); traces need ~50 GB an hour
#   AEIOU     the unpacked aeiou release (default: four directories above this script)
#   PY        a Python with vllm, lmcache, and the release's aeiou wheel installed (default python3)
#   MODEL     (default RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic; read from HF_HOME when it is there, else from Hugging Face, with HF_TOKEN if it asks for one)
#   HF_HOME, HF_TOKEN     Hugging Face's cache and token, for vLLM (default root's own ~/.cache/huggingface, and none)
#   G2_GB, G3_GB, G4_GB   LMCache's L1 (G2) and its two adapters' capacities, in 2^30 bytes as LMCache takes them (defaults 490, 7152, 7152:
#             the case's 526 GB and 7.68 TB)
#   SEEDS     the floor's seeds, the first run early and the rest last (default "1 2 3 4 5 6")
#   BUDGET_H  hours this node may be used, 0 for no limit (default 0): a phase that would not fit is skipped
#   BUDGET_FROM  what BUDGET_H counts from: `now`, the start of this `all` or phase, its checks passed (default), or `first`,
#             the start of the first `all` on this OUT, for one node's time given over several commands
#   CORPUS    1 to download the AgentX corpus and run its own sessions too (default 1); CORPUS_URL its address
#   CORPUS_PREFIX  the blocks of 64 tokens the corpus's sessions all start with, their system prompt and tool definitions, 0 for none
#             (default 511, the AgentX corpus's; a CORPUS_URL of your own needs its own: no trace tells it)
#   SUITE     0 to leave the suite out (default 1): it runs the case whole, over an hour, whatever LOAD_ARGS says
#   HOSTS     hosts for the suite's run across nodes, as aeiou-launch takes them (n1 n2, or n[1-4]; default none: this
#             node alone); each needs
#             the release at the same AEIOU path and ssh from this node without a password
#   RESULTS_SHARED   with HOSTS: a directory every host shares, not on G4_DIR's file system (aeiou run's check)
#   VLLM_ARGS, SERVER_ARGS   more flags of `vllm serve` and of `lmcache server`
#   COMPUTE_ARGS, LOAD_ARGS  more flags of `b200_load.py compute` and `run` (B200.md's short try)
#   PORT, SPORT, PROM        vLLM's port, LMCache's, and its HTTP server's, where its metrics are (defaults 8000, 5555, 9400)
#   TRACE_GB  the room a floor run's trace needs on OUT, in GB (default 75: about 1.5 h of engine at 50 GB an hour)
#   READY_S   seconds to wait for the engine to load (default 3600)
#   STEP_S    seconds any one other command of a phase may take, a datagen or an `aeiou run` the longest, before it is taken
#             for hung and ended (default 21600; the load ends by itself)
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
ENVF=${B200_ENV:-./b200.env}
case "$ENVF" in */*) ;; *) ENVF=./$ENVF ;; esac     # `.` looks for a bare name on PATH
# the file's settings exported (HF_HOME and HF_TOKEN are vLLM's to read), one already in the environment kept as it is
SETTINGS="G3_DIR G4_DIR OUT AEIOU PY MODEL HF_HOME HF_TOKEN G2_GB G3_GB G4_GB SEEDS BUDGET_H CORPUS SUITE CORPUS_URL CORPUS_PREFIX HOSTS RESULTS_SHARED BUDGET_FROM
    VLLM_ARGS SERVER_ARGS COMPUTE_ARGS LOAD_ARGS PORT SPORT PROM TRACE_GB READY_S STEP_S POLL_S ROOM_S DRY"
env_bad=
if [ -f "$ENVF" ]; then
    # a line that runs a command that is not there: `HOSTS=n1 n2` sets HOSTS for a command `n2` alone, and is lost
    env_bad=$(set -e; . "$ENVF" 2>&1 > /dev/null); case $? in 126|127) ;; *) env_bad= ;; esac
    for v in $SETTINGS; do eval "[ -z \"\${$v+x}\" ] || given_$v=\$$v"; done
    set -a; . "$ENVF"; set +a
    for v in $SETTINGS; do eval "[ -z \"\${given_$v+x}\" ] || $v=\$given_$v"; done
fi
AEIOU=${AEIOU:-$(cd "$KIT/../../../.." && pwd)}
PY=${PY:-python3}
MODEL=${MODEL:-RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic}
OUT=${OUT:-$HOME/aeiou-b200}
G3_DIR=${G3_DIR:-}; G4_DIR=${G4_DIR:-}; RESULTS_SHARED=${RESULTS_SHARED:-}
for v in AEIOU OUT G3_DIR G4_DIR RESULTS_SHARED; do  # absolute, no slash at the end: the traced paths are written so
    eval "a=\$$v"
    case "$a" in ""|/*) ;; *) a=$PWD/$a ;; esac
    while [ "$a" != "${a%/}" ] && [ "$a" != / ]; do a=${a%/}; done
    eval "$v=\$a"
done
BIN=$AEIOU/bin
if [ -d "$MODEL" ]; then MODEL=$(cd "$MODEL" && pwd); fi
case "${HF_HOME:-/}" in /*) ;; *) HF_HOME=$PWD/$HF_HOME ;; esac
G2_GB=${G2_GB:-490}; G3_GB=${G3_GB:-7152}; G4_GB=${G4_GB:-7152}
SEEDS=${SEEDS:-1 2 3 4 5 6}; SEEDS=$(set -f; echo $SEEDS)   # one blank between, none before: the first is what the first blank ends
BUDGET_H=${BUDGET_H:-0}; BUDGET_FROM=${BUDGET_FROM:-now}
CORPUS=${CORPUS:-1}
SUITE=${SUITE:-1}
AGENTX_URL=https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/main/traces.jsonl
CORPUS_URL=${CORPUS_URL:-$AGENTX_URL}
[ "$CORPUS_URL" != "$AGENTX_URL" ] || CORPUS_PREFIX=${CORPUS_PREFIX:-511}
CORPUS_PREFIX=${CORPUS_PREFIX:-}
HOSTS=${HOSTS:-}
VLLM_ARGS=${VLLM_ARGS:-}; SERVER_ARGS=${SERVER_ARGS:-}; COMPUTE_ARGS=${COMPUTE_ARGS:-}; LOAD_ARGS=${LOAD_ARGS:-}
PORT=${PORT:-8000}; SPORT=${SPORT:-5555}; PROM=${PROM:-9400}
READY_S=${READY_S:-3600}
STEP_S=${STEP_S:-21600}
TRACE_GB=${TRACE_GB:-75}
DRY=${DRY:-0}
CASE=$AEIOU/workloads/kvcache/lmcache-local-disk/cases/agentx-scout-b200
C=lmcache-local-disk/agentx-scout-b200
PARAMS="$CASE/llama4-scout.params.json $CASE/b200x8.params.json"
HOST=$(hostname -s 2>/dev/null || hostname)
G3=$G3_DIR/aeiou-b200-g3
G4=$G4_DIR/aeiou-b200-g4-$HOST
S3=$G3_DIR/aeiou-b200-suite                         # the suite's, on G3 and across HOSTS on G4
S4=$G4_DIR/aeiou-b200-suite-$HOST
export LMCACHE_TRACK_USAGE=false DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=0
# aeiou-launch's ssh: no password asked for, and a node that has gone given up after 5 minutes, not whenever TCP does
export AEIOU_RSH="${AEIOU_RSH:-ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=10}"

# a request holds a socket, and a login shell allows 1,024 files, the compute sweep's largest batch alone
case "$(ulimit -Sn)" in ?|??|???|????|?????) ulimit -Sn 65536 2>/dev/null || ulimit -Sn "$(ulimit -Hn)" ;; esac

say() { mkdir -p "$OUT"; printf '%s b200: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$OUT/b200.log" >&2; }
x() { say "run: $*"; [ "$DRY" = 1 ] || bound "$STEP_S" "$@"; }

# COMMAND, ended when it has not after SECONDS: a file system that no longer answers, or a driver, holds a `df` or an
# `nvidia-smi` for ever, and a day's phases behind it. Its exit status, or 124 when ended: asked first (TERM, to it
# alone: aeiou-launch ends its hosts' processes then), all under it after 20 s, and not waited for when even that does not
# end it. With GROWS, a file, the time begins again whenever that file has grown
HUNG=; GROWS=; PHASE=
bound() { # SECONDS COMMAND...
    lim=${HANG_S:-$1}; shift
    # in a $(...) or a pipe, and not in a phase, which `halt` ends: a key ends that shell and not COMMAND, started with
    # the key's signal ignored, which ran on without its limit and held the $(...) open
    read -r me _ < /proc/self/stat; [ "$me" = $$ ] || [ -n "$PHASE" ] || trap cut TERM INT HUP QUIT
    "$@" &
    HUNG=$!; be=$(born $HUNG); t1=$(date +%s); size=; nap=0.02
    while [ -n "$be" ] && [ "$(born $HUNG)" = "$be" ]; do
        if [ -n "$GROWS" ]; then
            now=$(ls -ln "$GROWS" 2>/dev/null); [ "$now" = "$size" ] || { size=$now; t1=$(date +%s); }
        fi
        if [ $(($(date +%s) - t1)) -ge "$lim" ]; then
            say "$1 has not ended${GROWS:+, nor written,} in $lim s: it is taken for hung, and ended ($*)"
            under1=$(tree $HUNG); kill $HUNG 2>/dev/null
            n1=0; while [ "$(born $HUNG)" = "$be" ] && [ $n1 -lt 20 ]; do sleep 1; n1=$((n1 + 1)); done
            [ "$(born $HUNG)" != "$be" ] || end_all $HUNG
            # shellcheck disable=SC2086
            signal KILL $under1                     # what it left, ending itself
            n1=0; while [ "$(born $HUNG)" = "$be" ] && [ $n1 -lt 5 ]; do sleep 1; n1=$((n1 + 1)); done
            [ "$(born $HUNG)" != "$be" ] || say "process $HUNG does not end even when killed (it waits in the kernel): left behind"
            HUNG=; r1=124; return 124
        fi
        sleep $nap; case $nap in 0.02) nap=0.1 ;; 0.1) nap=0.3 ;; *) nap=1 ;; esac
    done
    wait $HUNG; r1=$?; HUNG=
    return $r1
}
cut() { trap "" TERM INT HUP QUIT; [ -z "$HUNG" ] || end_all "$HUNG"; exit 143; }    # ended by a signal, with what is at work
is_dir() { bound 60 env test -d "$1"; }                      # DIR: there, and its file system answers
takes() { bound 60 mkdir "$1/aeiou-b200-probe$$" 2>/dev/null && bound 60 rmdir "$1/aeiou-b200-probe$$"; }     # DIR: root may make a directory in it
die() { say "error: $*"; exit 1; }
fail() { say "check: $*"; bad=1; }

# The settings that are numbers or yes and no, looked at before anything works with them: a `60m` compared as a number is
# an error at every look, and the wait it was to end has no end
kinds() {
    count_of() { # NAME LOWEST HIGHEST
        eval "v=\$$1"
        case "$v" in ""|*[!0-9]*|0[0-9]*|??????????*) ;; *) [ "$v" -ge "$2" ] && [ "$v" -le "$3" ] && return 0 ;; esac
        fail "$1 is '$v': give a whole number from $2 to $3, no unit"
    }
    number() { # NAME WHAT
        eval "v=\$$1"
        case "$v" in .*|0[0-9]*|*[!0-9.]*|*.*.*|*[!0-9]|"") ;; *) awk -v v="$v" -v z="$1" 'BEGIN {exit !(v > 0 || z == "BUDGET_H")}' && return 0 ;; esac
        fail "$1 is '$v': give a number of $2, no unit"
    }
    for v in G2_GB G3_GB G4_GB; do number $v "GiB above 0"; done
    number BUDGET_H "hours, 0 for no limit"
    count_of TRACE_GB 0 999999999; count_of READY_S 1 999999999; count_of STEP_S 1 999999999
    for v in PORT SPORT PROM; do count_of $v 1 65535; done
    [ "$PORT" != "$SPORT" ] && [ "$PORT" != "$PROM" ] && [ "$SPORT" != "$PROM" ] || fail "PORT, SPORT, and PROM ($PORT, $SPORT, $PROM) are not three ports"
    case "$BUDGET_FROM" in now|first) ;; *) fail "BUDGET_FROM is '$BUDGET_FROM': give now or first" ;; esac
    count_of CORPUS 0 1; count_of SUITE 0 1
    # a corpus's run by its name has it read under CORPUS=0 too
    of_corpus=$CORPUS; case "$cmd" in floor-corpus-*) of_corpus=1 ;; esac
    if [ "$of_corpus" = 1 ] && [ -z "$CORPUS_PREFIX" ]; then
        fail "CORPUS_URL is a corpus of your own: set CORPUS_PREFIX to the length of the system prompt, with its tool definitions, that all its sessions start with, in whole blocks of 64 tokens, 0 for none (511 if it is a copy of the AgentX corpus), or CORPUS=0 to go without it"
    elif [ "$of_corpus" = 1 ]; then count_of CORPUS_PREFIX 0 999999999; fi
    [ -n "$SEEDS" ] || fail "SEEDS names no seed: give whole numbers with spaces between, as \"1 2 3\""
    for s in $SEEDS; do is_seed "$s" || fail "SEEDS has $s: give whole numbers with spaces between, as \"1 2 3\""; done
    [ -z "$env_bad" ] || fail "$ENVF: $(echo "$env_bad" | tail -1 | sed 's/.*: \([^:]*: [^:]*\)$/\1/'): a value of several words needs quotes, as HOSTS=\"n1 n2\", and = no blanks about it"
}

# a directory this script owns, removed: only a path under G3_DIR or G4_DIR whose last part begins aeiou-b200-
drop() {
    [ -n "$G3_DIR" ] && [ -n "$G4_DIR" ] || die "refusing to empty $1: G3_DIR or G4_DIR is not set"
    case "$1" in "$G3_DIR"/aeiou-b200-*|"$G4_DIR"/aeiou-b200-*) ;; *) die "refusing to empty $1" ;; esac
    [ "$DRY" = 1 ] && return 0
    tries=0
    until bound 7200 rm -rf "$1"; do                # NFS keeps a file that was open for a while after
        [ $r1 != 124 ] || { say "cannot empty $1: its file system does not answer"; return 1; }
        tries=$((tries + 1)); [ $tries -lt 3 ] || { say "cannot empty $1"; return 1; }
        sleep "${POLL_S:-10}"
    done
}
fresh() { drop "$1" || return 1; say "run: empty $1"; [ "$DRY" = 1 ] || bound 60 mkdir -p "$1"; }   # and made anew

# A process this script started, kept in a file with the time it began (its 22nd field in /proc/PID/stat): a process id
# is given again, to anyone, after its process has ended or the node restarted. `pid_in` prints it while it still runs
born() { sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | awk '$1 != "Z" {print $20}'; }
note() { echo "$2 $(born "$2")" > "$1.new" && mv "$1.new" "$1"; }   # FILE PID; whole or not there
pid_in() { # FILE
    [ -f "$1" ] || return 1
    ( p=; b=; read -r p b < "$1"
    [ -n "$b" ] && [ "$(born "$p")" = "$b" ] && echo "$p" )
}

# PID's processes, itself and every one under it, each PID:BEGAN; and a signal to those of a list that still run
tree() {
    cat /proc/[0-9]*/stat 2>/dev/null | sed 's/^\([0-9]*\) (.*) . \([0-9]*\) .*/\1 \2/' | awk -v r="$1" '
        {kids[$2] = kids[$2] " " $1}
        END {n = 1; q[1] = r; for (i = 1; i <= n; i++) {print q[i]; m = split(kids[q[i]], k, " "); for (j = 1; j <= m; j++) q[++n] = k[j]}}' |
        while read -r p; do b=$(born "$p"); [ -z "$b" ] || echo "$p:$b"; done
}
signal() { # NAME PID:BEGAN...
    sig=$1; shift                                    # `bound` calls this under any function: no name of theirs
    for e in "$@"; do [ "$(born "${e%:*}")" != "${e#*:}" ] || kill "-$sig" "${e%:*}" 2>/dev/null; done
}

# PID and every process under it ended, each held first, so that none starts another past the list
end_all() { # PID
    was=none; while is=$(tree "$1"); [ "$is" != "$was" ]; do was=$is; signal STOP $is; done
    signal KILL $is
}

# the processes under DIR's vLLM and server kept in a file while each still runs, so that its workers, which hold the
# GPUs, are known when it has died first
family() { # DIR
    for q in vllm server; do
        p=$(pid_in "$1/$q.pid") && tree "$p" > "$1/$q.tree.new" && mv "$1/$q.tree.new" "$1/$q.tree"
    done
}

# a process whose id could not be kept (OUT is full) is one that nothing would stop: ended at once, and the engine with it
unnoted() { # PID...
    echo "b200.sh: a process id could not be written in $d (is OUT full?): what was started is ended" >&2
    for q in "$@"; do end_all "$q"; done
    exit 1
}

# the engine: LMCache's server (unless MODE is vllm) and vLLM on its connector, run in the foreground until ended
stack() { # MODE DIR
    mode=$1; d=$2
    adapter() { printf '{"type":"fs_native","base_path":"%s","max_capacity_gb":%s,"eviction":{"eviction_policy":"LRU"}}' "$1" "$2"; }
    kv=""
    if [ "$mode" != vllm ]; then
        l2="--l2-adapter $(adapter "$G3" "$G3_GB")"
        [ "$mode" = g4 ] && l2="$l2 --l2-adapter $(adapter "$G4" "$G4_GB")"
        # shellcheck disable=SC2086
        # its metrics are on its HTTP server (0.5.5: nothing listens on --prometheus-port when this command starts it)
        lmcache server --host localhost --port "$SPORT" --http-host 127.0.0.1 --http-port "$PROM" --chunk-size 256 \
            --l1-size-gb "$G2_GB" --eviction-policy LRU $l2 $SERVER_ARGS > "$d/server.log" 2>&1 &
        note "$d/server.pid" $! || unnoted $!
        srv=$!
        kv='{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"tcp://localhost","lmcache.mp.port":'"$SPORT"'}}'
    fi
    # shellcheck disable=SC2086
    vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size 8 --max-model-len 1000000 --max-num-seqs 1024 \
        --enable-prompt-tokens-details ${kv:+--kv-transfer-config "$kv"} $VLLM_ARGS > "$d/vllm.log" 2>&1 &
    note "$d/vllm.pid" $! || unnoted $! ${srv:-}
    trap 'for f in vllm server; do q=$(pid_in "$d/$f.pid") && kill "$q" 2>/dev/null; done' TERM INT QUIT
    wait
}

# the engine asked what it serves, for PROBE_S seconds at most: one may take the connection and never answer
ask() { curl -sf --noproxy 127.0.0.1 -m "${PROBE_S:-10}" "http://127.0.0.1:$PORT/v1/models"; }

# of PORTs, those something here listens on already, at every address or this host's own (127.0.0.1, ::1)
listening() { # PORT...
    for p in "$@"; do
        awk -v p=":$(printf '%04X' "$p")" '$4 == "0A" && substr($2, length($2) - 4) == p {
            a = substr($2, 1, length($2) - 5); if (a ~ /^0+$/ || a ~ /0100007F$/ || a ~ /^0+01000000$/) on = 1} END {exit !on}' \
            /proc/net/tcp /proc/net/tcp6 2>/dev/null && echo "$p"
    done
}

# start the engine in DIR, under an eBPF capture of its whole process tree when TRACED is 1, and wait until it answers
start() { # MODE DIR TRACED
    mode=$1; d=$2
    mkdir -p "$d"
    if [ "$3" = 1 ]; then
        roots="--root $G3"
        [ "$mode" = g4 ] && roots="$roots --root $G4"
        hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
        [ -d "$hub" ] && roots="$roots --root $hub"
        [ -d "$MODEL" ] && roots="$roots --root $MODEL"
        # shellcheck disable=SC2086
        set -- "$BIN/aeiou-trace" capture --source ebpf $roots -o "$d/cap" -- sh "$KIT/b200.sh" _stack "$mode" "$d"
    else
        set -- sh "$KIT/b200.sh" _stack "$mode" "$d"
    fi
    say "run: $* (in the background)"
    [ "$DRY" = 1 ] && return 0
    ask > /dev/null 2>&1; if [ $? != 7 ]; then        # curl's 7: nothing listens there
        say "something already answers on port $PORT, not this phase's engine: end it (sh b200.sh stop, with its OUT) or set PORT"; return 1
    fi
    busy=; [ "$mode" = vllm ] || busy=$(listening "$SPORT" "$PROM" | tr '\n' ' ')
    [ -z "$busy" ] || { say "something already listens on port ${busy% }, LMCache's in this phase: end it or set SPORT or PROM"; return 1; }
    "$@" > "$d/stack.log" 2>&1 &
    p=$!
    if ! note "$d/stack.pid" $p; then
        end_all $p; say "the engine's process id could not be written in $d (is OUT full?): it is ended"; return 1
    fi
    t0=$(date +%s)
    while :; do
        family "$d"
        for q in vllm server stack; do              # the stack outlives one of its two processes, so each is looked at
            [ ! -f "$d/$q.pid" ] || pid_in "$d/$q.pid" > /dev/null || {
                say "$q ended before the engine answered: $d/stack.log, $d/server.log, $d/vllm.log"; stop_in "$d"; return 1; }
        done
        ask > /dev/null 2>&1 && break
        waited=$(($(date +%s) - t0))
        [ "$waited" -ge "$READY_S" ] && { say "the engine did not answer in $READY_S s"; stop_in "$d"; return 1; }
        sleep "${POLL_S:-10}"
    done
    say "the engine answers after $(($(date +%s) - t0)) s"
}

# DIR: vLLM first, then the server, then the capture (or the stack) ends by itself. A capture writes its trace then,
# tens of GB, so it is waited for as long as its directory changes, and ended (1 returned) after STALL_S without
stop_in() {
    d=$1
    [ "$DRY" = 1 ] && { say "run: stop the engine in $d"; return 0; }
    family "$d"
    for q in vllm server; do
        under=$(cat "$d/$q.tree" 2>/dev/null)
        pid=$(pid_in "$d/$q.pid") && kill "$pid" 2>/dev/null
        n=0; while pid_in "$d/$q.pid" > /dev/null && [ $n -lt 180 ]; do sleep 1; n=$((n + 1)); done
        # shellcheck disable=SC2086
        [ -z "${under:-}" ] || signal KILL $under       # itself if it still runs, and any worker it left: they hold the GPUs
        rm -f "$d/$q.pid" "$d/$q.tree"
    done
    n=0; was=; stuck=0
    while pid_in "$d/stack.pid" > /dev/null; do
        is=$(ls -ln "$d/cap" 2>/dev/null)
        [ "$is" = "$was" ] || { was=$is; n=0; }
        if [ $n -ge "${STALL_S:-600}" ]; then
            say "the capture has written nothing for $n s: ended, its raw record kept in $d/cap"
            kill -9 "$(pid_in "$d/stack.pid")" 2>/dev/null; stuck=1; break
        fi
        sleep 1; n=$((n + 1))
    done
    rm -f "$d/stack.pid"
    return $stuck
}

# whether DIR, a capture's, holds a whole trace, by its own record; why not, said
whole() { # DIR
    [ "$DRY" = 1 ] && return 0
    why=$(bound 600 "$PY" -c 'import json, os, sys
r = json.load(open(sys.argv[1] + "/capture.json"))
if r.get("complete") is not True: sys.exit("; ".join(r.get("incomplete_because") or ["its record says it is not complete"]))
if not os.path.getsize(sys.argv[1] + "/trace.txt"): sys.exit("trace.txt is empty")' "$1" 2>&1) && return 0
    say "no whole trace in $1: $(printf '%s\n' "$why" | tail -1)"; return 1
}

# One b200.sh at a time works on OUT: `driver.pid` names it, `work.pid` the phase it runs in the background, so that a
# signal is acted on at once. Interrupted, it stops its phase and the engine; one killed outright left them to `stop`,
# or to the next b200.sh, which stops them before it starts
halt() {
    [ -z "$HUNG" ] || end_all "$HUNG"               # a command of this process's own, not of the phase's
    { w=$(pid_in "$OUT/work.pid") || { w=$EARLY; [ -n "$w" ]; }; } && {
        # held first, or a command it starts after the list below is made would be on no list, and run on without it
        kill -STOP "$w"
        n=0; while case "$(sed 's/.*) //' "/proc/$w/stat" 2>/dev/null)" in T*|Z*|"") false ;; esac && [ $n -lt 50 ]; do sleep 0.1; n=$((n + 1)); done
        # the phase and its load, not the engine, which is ended in its own order below
        keep=" "; for f in "$OUT"/*/stack.pid; do s=$(pid_in "$f") && keep="$keep$(tree "$s" | tr '\n' ' ')"; done
        mine=; asked=; for e in $(tree "$w"); do case "$keep" in *" $e "*) ;; *) mine="$mine $e" ;; esac; done
        # the phase and the commands it called asked first, not what those started: aeiou-launch ends its other hosts'
        # processes through the ssh sessions under it; then all ended
        for e in $mine; do
            up=$(sed 's/.*) //' "/proc/${e%:*}/stat" 2>/dev/null | awk '{print $2}')
            [ "${e%:*}" != "$w" ] && [ "$up" != "$w" ] || asked="$asked $e"
        done
        # shellcheck disable=SC2086
        signal TERM $asked
        kill -CONT "$w" 2>/dev/null
        n=0; while [ -n "$mine" ] && [ $n -lt 20 ]; do
            sleep 1; n=$((n + 1)); was=$mine; mine=      # what still runs of them, and what it has started since
            for e in $was; do [ "$(born "${e%:*}")" != "${e#*:}" ] || mine="$mine $(tree "${e%:*}" | tr '\n' ' ')"; done
            mine=$(for e in $mine; do echo "$e"; done | sort -u | tr '\n' ' '); mine=${mine% }
        done
        # shellcheck disable=SC2086
        signal KILL $mine
    }
    rm -f "$OUT/work.pid"
    for d in "$OUT"/*/; do for q in vllm server stack; do [ ! -f "$d$q.pid" ] || { stop_in "${d%/}"; break; }; done; done
    clear_tiers
}
# a signal that comes while `work` starts a phase, and before its process is noted, is acted on once it is: `halt` would
# find no phase. EARLY is then that process, whose note a Ctrl-C may have ended (it goes to every process of the terminal)
STARTING=; EARLY=
interrupted() {
    [ -z "$STARTING" ] || { EARLY=none; return 0; }
    trap "" TERM INT HUP QUIT; say "interrupted: stopping the phase and the engine"; halt; pack_results; exit 143
}
begin() {
    mkdir -p "$OUT"
    [ "$DRY" = 1 ] && return 0
    q=$(pid_in "$OUT/driver.pid") && die "another b200.sh is running on $OUT (process $q): nothing started; end it with: sh b200.sh stop"
    note "$OUT/driver.pid" $$ || die "OUT ($OUT) cannot be written: is it full? Nothing started"
    trap 'rm -f "$OUT/driver.pid"' EXIT
    trap interrupted TERM INT HUP QUIT
    if [ -f "$OUT/work.pid" ] || ls "$OUT"/*/stack.pid > /dev/null 2>&1; then
        say "an earlier b200.sh was killed: what it left running is stopped first"; halt
    fi
}
work() { # COMMAND...: in the background, waited for
    STARTING=1
    { PHASE=1; "$@"; } &
    w=$!
    if [ "$DRY" != 1 ] && ! note "$OUT/work.pid" $w; then
        end_all $w; say "OUT ($OUT) cannot be written: is it full? The phase is ended"
    fi
    STARTING=; [ -z "$EARLY" ] || { EARLY=$w; interrupted; }
    wait $w; back=$?
    rm -f "$OUT/work.pid"
    return $back
}
stop() {
    [ "$(id -u)" = 0 ] || { echo "b200.sh stop: run as root, as b200.sh itself is: another user cannot end its processes" >&2; exit 1; }
    set -- "$OUT"/*/stack.pid "$OUT/work.pid" "$OUT/driver.pid"
    for f in "$@"; do [ ! -f "$f" ] || set -- found; done
    [ "$1" = found ] || {
        echo "b200.sh stop: no b200.sh is at work on OUT, $OUT: nothing ended. One on another OUT is ended with its own: OUT=DIR sh b200.sh stop, or from the directory of its b200.env" >&2; return 0; }
    q=$(pid_in "$OUT/driver.pid") && {
        echo "b200.sh stop: ending process $q, its phase, and the engine" >&2
        kill "$q" || exit 1
        while pid_in "$OUT/driver.pid" > /dev/null; do sleep 1; done
    }
    halt
}

# Says which of DIR's engine processes has ended; 1 when none has
ended_in() { # DIR
    for q in vllm server stack; do
        [ ! -f "$1/$q.pid" ] || pid_in "$1/$q.pid" > /dev/null || {
            say "$q ended under the load: $1/stack.log, $1/server.log, $1/vllm.log"; return 0; }
    done
    return 1
}
# COMMAND, the load on DIR's engine, ended with the engine when one of its processes ends under it
load() { # DIR COMMAND...
    d=$1; shift
    say "run: $*"
    [ "$DRY" = 1 ] && return 0
    family "$d"
    "$@" &
    l=$!; began=$(born "$l")
    while [ -n "$began" ] && [ "$(born "$l")" = "$began" ]; do
        ended_in "$d" && { end_all "$l"; wait "$l"; return 1; }
        sleep 2
    done
    # refused at every connection, a load may fail sooner than it is looked at: the engine's end is still the reason
    wait "$l" || { back=$?; ended_in "$d" && back=1; return $back; }
}

# the budget's hours, and how long this OUT has been worked on for `status`: since OUT/started, written once the checks
# have passed, or since this command began when BUDGET_H counts from now and it is a phase alone
clock() { # all|one
    [ "$DRY" = 1 ] && return 0
    if [ "$BUDGET_FROM" = first ] && [ -s "$OUT/started" ]; then return 0; fi
    since=$(date +%s)
    [ "$1" = one ] || echo "$since" > "$OUT/started"
}
hours_used() { [ -z "${since:-}" ] || { awk -v s="$since" -v n="$(date +%s)" 'BEGIN{printf "%.2f", (n-s)/3600}'; return; }
     [ -f "$OUT/started" ] && awk -v s="$(cat "$OUT/started")" -v n="$(date +%s)" 'BEGIN{printf "%.2f", (n-s)/3600}' || echo 0; }

# The memory a process here may still take, in GB of 2^30: MemAvailable, or a limit of this script's memory cgroup or of
# one above it when that is less, v2's (`0::PATH`) and v1's (its `memory` controller)
mem_gb() {
    r=${MEM_ROOT:-}
    {
        awk '/^MemAvailable:/ {printf "%.0f\n", $2 * 1024}' "$r/proc/meminfo"
        while IFS=: read -r _ ctl at; do
            case ",$ctl," in
                ,,) top=$r/sys/fs/cgroup; f=memory.max ;;
                *,memory,*) top=$r/sys/fs/cgroup/memory; f=memory.limit_in_bytes ;;
                *) continue ;;
            esac
            at=${at%/}
            while :; do cat "$top$at/$f"; [ -n "$at" ] || break; at=${at%/*}; done
        done < "$r/proc/self/cgroup"
    } 2>/dev/null | awk '/^[0-9]+$/ && (m == "" || $1 + 0 < m) {m = $1 + 0} END {printf "%d", m / 1073741824}'
}

# HOSTS as aeiou-launch expands them (`n[1-4]` is four nodes), one a line by rank: its ssh replaced by echo, nothing run
nodes() { ( set -f; AEIOU_RSH=echo "$BIN/aeiou-launch" $HOSTS -- true ) | sort -t ' ' -k 1.2n | sed -n 's/^\[[0-9]* \([^]]*\)\] .*/\1/p'; }

# Each node of HOSTS asked by aeiou-launch for its release's version, over an ssh that asks nobody for anything: said for
# each one that does not answer in HOSTS_S seconds, or with this node's version; 1 when there is one
answer() { # NODE...
    want=$("$BIN/aeiou" --version); n=0; off=0
    t=$(mktemp -d) || return 1                                      # aeiou-launch's files, which a time run out leaves
    got=$(TMPDIR=$t timeout -k 5 "${HOSTS_S:-40}" \
        "$BIN/aeiou-launch" "$@" -- sh -c '"$0" --version' "$BIN/aeiou" 2>&1 < /dev/null)
    rm -rf "$t"
    for h in "$@"; do
        is=$(printf '%s\n' "$got" | awk -v p="[$n $h] " 'index($0, p) == 1 {l = substr($0, length(p) + 1)} END {print l}')
        case "$is" in
            "$want") ;;
            "aeiou "*) off=1; say "check: HOSTS: $h has $is, this node $want" ;;
            *) off=1; say "check: HOSTS: $h does not answer: ${is:-nothing in ${HOSTS_S:-40} s}" ;;
        esac
        n=$((n + 1))
    done
    [ $off = 1 ] || say "check: HOSTS: all $n answer, with $want"
    return $off
}

free_gb() { bound 60 df -P -B1000000000 "$1" | awk 'NR==2{f=$4} END {print f + 0}'; }        # GB of 10^9 free where DIR is

# What a phase needs, in GB of 10^9. LMCache's max_capacity_gb is in 2^30 bytes and it evicts from 0.8 of it, checked
# each second while a floor stores about 4 GB a second: 0.83 of it. The suite's G3 is the case's own whatever G3_GB is:
# 7.68 TB, so 6.4 (shape.json: 6.05 TB left at the end of the run)
SUITE_GB=6400
tier_gb() { awk -v g="$1" 'BEGIN{printf "%d", g * 1.073741824 * 0.83 + 1}'; }
# DIR's room: what is free, and, when that is under GB, what this script's own directories there hold
room() { # DIR GB OWN...
    have=$(free_gb "$1"); need=$2; shift 2
    if [ "${have:-0}" -lt "$need" ]; then
        for o in "$@"; do is_dir "$o" && have=$((have + $(bound 600 du -s -B1000000000 "$o" 2>/dev/null | awk '{n = $1} END {print n + 0}'))); done
    fi
    echo "$have"
}
# whether RESULTS is on DIR's file system, where `aeiou run` refuses to write its report: a hard link, as it tries
one_fs() { # RESULTS DIR
    [ "$DRY" != 1 ] || return 1
    probe=.probe$$; bound 60 touch "$1/$probe" || return 1
    bound 60 ln "$1/$probe" "$2/aeiou-b200-probe$$" 2>/dev/null; same=$?
    bound 60 rm -f "$1/$probe" "$2/aeiou-b200-probe$$"
    return $same
}
# why phase NAME has not the room it needs, or nothing
lacks() { # NAME
    [ "$DRY" = 1 ] && return 0
    case "$1" in
        floor-*) n=$(tier_gb "$G3_GB"); f=$(room "$G3_DIR" "$n" "$G3" "$S3")
            [ "$f" -ge "$n" ] || echo "G3_DIR has $f GB free, $1 needs $n (or set G3_GB to at most $((f * 100 / 90)))" ;;
        suite) f=$(room "$G3_DIR" "$SUITE_GB" "$G3" "$S3")
            [ "$f" -ge "$SUITE_GB" ] || echo "G3_DIR has $f GB free, the suite needs $SUITE_GB GB, the case's G3 filled"
            one_fs "$OUT" "$G3_DIR" && echo "OUT is on G3_DIR's file system, the storage under test, where aeiou run refuses to write its report" ;;
    esac
    case "$1" in corpus|compute|suite) n=1; [ "$1" != corpus ] || n=5
        f=$(free_gb "$OUT"); [ "$f" -ge $n ] || echo "OUT has $f GB free, $1 needs $n" ;; esac
    case "$1" in floor-g4-*) n=$(tier_gb "$G4_GB"); f=$(room "$G4_DIR" "$n" "$G4" "$S4")
        [ "$f" -ge "$n" ] || echo "G4_DIR has $f GB free, $1 needs $n (or set G4_GB to at most $((f * 100 / 90)))" ;; esac
    case "$1" in floor-*) f=$(free_gb "$OUT")
        [ "$f" -ge "$TRACE_GB" ] || echo "OUT has $f GB free, a floor run's trace needs $TRACE_GB (TRACE_GB)" ;; esac
}
# this script's directories on G3 and G4 removed, before a phase and after it: no two phases' files fit side by side
clear_tiers() { for g in "$G3" "$S3" "$G4" "$S4"; do ! is_dir "$g" || drop "$g"; done; }
# of those phase NAME starts from, the ones that could not be emptied
unclean() { # NAME
    [ "$DRY" = 1 ] && return 0
    case "$1" in floor-g4-*) set -- "$G3" "$S3" "$G4" "$S4" ;; floor-*|suite) set -- "$G3" "$S3" ;; *) return 0 ;; esac
    for g in "$@"; do is_dir "$g"; case $? in 1) ;; *) printf '%s ' "$g" ;; esac; done
}

# the floor runs of `all`, by phase name, and the GB their traces still need on OUT
floors() {
    echo "floor-${SEEDS%% *} floor-g4-${SEEDS%% *}"
    [ "$CORPUS" = 1 ] && echo "floor-corpus-${SEEDS%% *}"
    for s in $SEEDS; do [ "$s" = "${SEEDS%% *}" ] || echo "floor-$s"; done
}
traces_need() { n=0; for f in $(floors); do [ -f "$OUT/$f/DONE" ] || n=$((n + TRACE_GB)); done; echo $n; }

# an earlier try of the phase in DIR, not done: moved whole to OUT/try-N-PHASE (a name `floor-*` does not take in), less
# its trace when OUT is short of room
aside() { # DIR
    [ -f "$1/phase.log" ] || return 0
    k=1; while [ -e "$OUT/try-$k-$(basename "$1")" ]; do k=$((k + 1)); done
    old=$OUT/try-$k-$(basename "$1")
    mv "$1" "$old" || return 1
    say "$(basename "$1"): an earlier try did not end well: kept as $old"
    if [ -d "$old/cap" ] && [ "$(free_gb "$OUT")" -lt "$(traces_need)" ]; then
        rm -f "$old/cap/trace.txt" "$old/cap/syscalls.bin"
        say "$old: its trace removed: $(free_gb "$OUT") GB free on OUT, about $(traces_need) GB of traces still to come"
    fi
}

# how this b200.sh ends: 1 when a phase failed or the results are not packed as they last stood, else 3 when one was skipped or left a part out, else 0
FAILED=0; SKIPPED=0; UNPACKED=0
outcome() { [ $FAILED$UNPACKED = 00 ] || return 1; [ $SKIPPED = 0 ] || return 3; }
failed() { mkdir -p "$d"; echo "$1" > "$d/FAILED"; say "$name: FAILED: $1"; FAILED=1; }     # before it began, and why
# a part of the phase in DIR not run, and why: the phase is done, and `status` says what it is without
left_out() { say "$(basename "$1"): $2"; [ "$DRY" = 1 ] || echo "$2" >> "$1/LEFT_OUT"; } # DIR WHY

# run phase NAME (about HOURS long) as FUNC ARGS, once: DONE, FAILED, or SKIPPED in OUT/NAME/
phase() { # NAME HOURS FUNC ARGS...
    name=$1; h=$2; shift 2
    d=$OUT/$name
    [ -f "$d/DONE" ] && { say "$name: done before"; [ ! -f "$d/LEFT_OUT" ] || SKIPPED=1; return 0; }
    if awk -v u="$(hours_used)" -v h="$h" -v b="$BUDGET_H" 'BEGIN{exit !(b + 0 > 0 && u + h > b + 0)}'; then
        mkdir -p "$d"; echo "budget: $(hours_used) h used of $BUDGET_H, this phase about $h h" > "$d/SKIPPED"
        say "$name: skipped, $(cat "$d/SKIPPED")"; SKIPPED=1; return 0
    fi
    aside "$d" || { failed "its earlier try could not be moved aside in $OUT"; return 0; }
    clear_tiers
    full=$(unclean "$name"); [ -z "$full" ] || { failed "not emptied, and it starts from nothing: ${full% }"; return 0; }
    n=0; while why=$(lacks "$name"); case "$why" in *"GB free"*) [ $n -lt "${ROOM_S:-600}" ] ;; *) false ;; esac; do
        [ $n -gt 0 ] || say "$name: waiting up to ${ROOM_S:-600} s for room, a file system may free it late: $why"
        sleep "${POLL_S:-10}"; n=$((n + ${POLL_S:-10}))
    done
    if [ -n "$why" ]; then
        mkdir -p "$d"; echo "room: $why" > "$d/SKIPPED"; say "$name: skipped, $(cat "$d/SKIPPED")"; SKIPPED=1; return 0
    fi
    mkdir -p "$d"; rm -f "$d/FAILED" "$d/SKIPPED"
    say "$name: start (about $h h)"
    if [ "$DRY" = 1 ]; then log=/dev/stderr; else log=$d/phase.log; fi
    if work "$@" "$d" >> "$log" 2>&1; then date -u +%Y-%m-%dT%H:%M:%SZ > "$d/DONE"; say "$name: done"; [ ! -f "$d/LEFT_OUT" ] || SKIPPED=1
    else rc=$?; echo "$rc" > "$d/FAILED"; say "$name: FAILED ($rc), see $d/phase.log"; FAILED=1; fi
    clear_tiers
    pack_results; UNPACKED=$?
}

ph_corpus() { # DIR
    # given up, and tried again, when it brings under 0.2 MB a second for NET_S seconds: --retry alone waits on one that stands still
    x curl -fL --retry 3 --connect-timeout 30 --speed-limit 200000 --speed-time "${NET_S:-120}" -o "$1/traces.jsonl" "$CORPUS_URL" && x "$PY" "$KIT/read_agentx.py" "$1/traces.jsonl" -o "$1/trace.jsonl" &&
        # one the load would refuse (CORPUS_URL's own), refused here, before an engine is loaded for it
        x "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import heldout; heldout.of_blocks(heldout.prompt_trace.read(sys.argv[2])[0], sys.argv[2])' "$KIT" "$1/trace.jsonl"
}

ph_compute() { # DIR
    start vllm "$1" 0 || return 1
    load "$1" "$PY" "$KIT/b200_load.py" compute --url "http://127.0.0.1:$PORT" --model "$MODEL" --params $PARAMS $COMPUTE_ARGS -o "$1/compute.json"; rc=$?
    stop_in "$1"
    x "$PY" "$KIT/b200_load.py" g1 "$1/vllm.log" --params $PARAMS > "$1/g1.json" || left_out "$1" "vLLM's log gives no KV cache size: g1.json is without it"
    return $rc
}

ph_floor() { # SEED SOURCE MODE DIR: a run of the case's sessions on an engine whose G3 (and G4) start empty, traced
    seed=$1; src=$2; mode=$3; d=$4
    fresh "$G3" || return 1
    [ "$mode" = g4 ] && { fresh "$G4" || return 1; }
    trace=""
    if [ "$src" = corpus ]; then
        [ -f "$OUT/corpus/DONE" ] || [ "$DRY" = 1 ] || { say "no corpus: run the corpus phase first"; return 1; }
        trace="--trace $OUT/corpus/trace.jsonl --main-prefix $CORPUS_PREFIX"
    fi
    start "$mode" "$d" 1 || return 1
    # shellcheck disable=SC2086
    load "$d" "$PY" "$KIT/b200_load.py" run --params $PARAMS --seed "$seed" $trace --url "http://127.0.0.1:$PORT" --model "$MODEL" \
        --metrics-url "http://127.0.0.1:$PROM/metrics" $LOAD_ARGS -o "$d/run.jsonl"; rc=$?
    stop_in "$d" || return 1
    x "$PY" "$KIT/b200_load.py" g1 "$d/vllm.log" --params $PARAMS > "$d/g1.json" || left_out "$d" "vLLM's log gives no KV cache size: g1.json is without it"
    whole "$d/cap" || return 1                      # the trace is what the phase is for
    roots="--root $G3"; [ "$mode" = g4 ] && roots="$roots --root $G4"
    # shellcheck disable=SC2086
    x "$BIN/aeiou-trace" metrics $roots -o "$d/metrics.json" "$d/cap/trace.txt" || { say "the metrics failed; the trace is kept"; rc=1; }
    # a few requests failed and the run stands (b200_load.py's run_status): done, and said
    if [ $rc = 3 ]; then
        left_out "$d" "$(tail -n 1 "$d/run.jsonl" | sed -n 's/.*"issued": \([0-9]*\).*"errors": \([0-9]*\).*/\2 of \1/p') requests failed, no more than one in 1,000: \`err\` in run.jsonl says why"; rc=0
    fi
    return $rc
}

ph_suite() { # DIR: the case run by aeiou on this node's G3 directory, and across HOSTS on G4 when given
    d=$1; s=$S3
    x "$BIN/aeiou" dry-run --workloads "$AEIOU/workloads" --case "$C" --replicas 1 --seed 1 > "$d/dry-run.txt" || return 1
    fresh "$s" || return 1
    x "$BIN/aeiou" datagen --workloads "$AEIOU/workloads" --case "$C" --replicas 1 --seed 1 --root "$s" || return 1
    x "$BIN/aeiou" run --workloads "$AEIOU/workloads" --case "$C" --replicas 1 --seed 1 --root "$s" \
        --expect-demand 5b3806ddaa4308e9 --results "$d/run"; rc=$?
    [ $rc = 3 ] && rc=0                             # ran, and missed the SLA: a result
    if [ -n "$HOSTS" ] && [ -z "$RESULTS_SHARED" ]; then
        left_out "$d" "HOSTS without RESULTS_SHARED: the run across nodes is left out"
    elif [ -n "$HOSTS" ]; then
        on=$(nodes | tr '\n' ' '); n=$(echo $on | wc -w); s4=$S4; to=$RESULTS_SHARED/aeiou-b200-run$n-$HOST-$(date +%s)
        [ "$n" -gt 0 ] || { left_out "$d" "aeiou-launch takes no host from HOSTS ($HOSTS): the run across nodes is left out"; return $rc; }
        drop "$s"
        if one_fs "$RESULTS_SHARED" "$G4_DIR"; then
            left_out "$d" "RESULTS_SHARED is on G4_DIR's file system, where aeiou run refuses to write its report: the run across nodes is left out"; return $rc
        fi
        if [ "$DRY" != 1 ] && [ "$(room "$G4_DIR" $((n * SUITE_GB)) "$G4" "$s4")" -lt $((n * SUITE_GB)) ]; then
            left_out "$d" "G4_DIR has not the $((n * SUITE_GB)) GB free the run across $n nodes needs: it is left out"; return $rc
        fi
        fresh "$s4" || { left_out "$d" "$s4 could not be emptied: the run across $n nodes is left out"; return $rc; }
        # shellcheck disable=SC2086
        x "$BIN/aeiou-launch" $on -- "$BIN/aeiou" datagen --workloads "$AEIOU/workloads" --case "$C" --replicas "$n" --seed 1 --root "$s4" || return 1
        # shellcheck disable=SC2086
        x "$BIN/aeiou-launch" $on -- "$BIN/aeiou" run --workloads "$AEIOU/workloads" --case "$C" --replicas "$n" --seed 1 \
            --root "$s4" --results "$to"; r2=$?
        [ $r2 = 3 ] && r2=0
        if ! bound 60 sh -c 'ls -d "$1"-*' ls "$to" > /dev/null 2>&1; then [ "$DRY" = 1 ] || say "the run across $n nodes left no report in $RESULTS_SHARED"; [ "$DRY" = 1 ] || [ $r2 != 0 ] || r2=1
        elif ! x cp -r "$to"-* "$d/"; then say "its report could not be copied into $d (is OUT full?): it is in $RESULTS_SHARED, $(basename "$to")-*"; [ $r2 != 0 ] || r2=1; fi
        [ $rc = 0 ] && rc=$r2
    fi
    return $rc
}

# What this script makes in OUT and sends, by name, those that are there: OUT may be a disk's top, with a person's own
# files, b200.env, or HF_HOME and its token in it
is_ours() { # NAME
    case "$1" in b200.log|started) return 0 ;; esac
    phase=${1#try-[0-9]*-}
    case "$phase" in
        check|corpus|compute|suite) ;;
        floor-corpus-*) is_seed "${phase#floor-corpus-}" ;;
        floor-g4-*) is_seed "${phase#floor-g4-}" ;;
        floor-*) is_seed "${phase#floor-}" ;;
        *) return 1 ;;
    esac
}
# PATH, when it is a link, leads to something, and to no directory that holds OUT, which would pack itself
leads() { # PATH
    [ -L "$1" ] || return 0
    [ -e "$1" ] || return 1
    [ -d "$1" ] || return 0
    to=$(cd "$1" && pwd -P) || return 1
    case "$(cd "$OUT" && pwd -P)/" in "${to%/}"/*) return 1 ;; esac
}
ours() { ( cd "$OUT" && for n in *; do [ ! -e "$n" ] || ! is_ours "$n" || ! leads "$n" || echo "$n"; done ) }
others() { ( cd "$OUT" && for n in * .[!.]* ..?*; do
    case "$n" in pack|driver.pid*|work.pid*) continue ;; esac
    [ ! -e "$n" ] && [ ! -L "$n" ] || is_ours "$n" || printf '%s ' "$n"
done ) }
# The files of DIR/PHASE..., each name ended by a NUL. A phase, or its cap, that was moved to another disk and linked is
# followed: tar packs a link as a link. No other link is, wherever it leads; `unfollowed` names those
files() { # PATH...
    for p in "$@"; do [ ! -L "$p/cap" ] || ! leads "$p/cap" || set -- "$@" "$p/cap"; done
    packed find -H "$@" -ignore_readdir_race ! -type l -print0 || echo failed > "$part.bad"      # one it could not look at: no pack
}
unfollowed() { ( cd "$OUT" && for n in *; do
    is_ours "$n" || continue
    leads "$n" || { [ ! -L "$n" ] || printf '%s ' "$n"; continue; }
    find -H "$n" -type l | while IFS= read -r l; do [ "$l" = "$n/cap" ] && leads "$l" || printf '%s ' "$l"; done
done ) }
# and of those, less the raw traces and the corpus, what the results tarball takes
small() { # PATH...
    files "$@" | LC_ALL=C grep -zvE '/cap/(trace\.txt|syscalls\.bin|requests\.bin)$|/traces\.jsonl$|/trace\.jsonl[^/]*$'
}

# HF_TOKEN's value taken out of every log and result that is packed, were a tool to print it; never on a command line. A
# log with a NUL byte in it is a log all the same (-a)
redact() { # NAME... in OUT
    [ -n "${HF_TOKEN:-}" ] || return 0
    ( cd "$OUT" && export HF_TOKEN LC_ALL=C && small "$@" |
        xargs -0 -r sh -c 'printf "%s\n" "$HF_TOKEN" | grep -laF -D skip -d skip -f - -- "$@"' sh ) | while IFS= read -r f; do
        printf 's/%s/<redacted>/g\n' "$(printf '%s' "$HF_TOKEN" | sed 's/[][\/.*^$]/\\&/g')" | LC_ALL=C sed --follow-symlinks -i -f /dev/stdin "$OUT/$f"
        say "HF_TOKEN's value was in $OUT/$f: taken out"
    done
}

# tar's 1 is a file that changed as it was read (a log): packed all the same
# One that went between the listing and the packing (`pack` by hand while `all` moves a try aside) is said, and the rest
# packed; find lists with the same rule
packed() { # COMMAND...
    true > "$part.said$1" || return 1
    LC_ALL=C "$@" 2> "$part.said$1"; r3=$?
    gone=$(sed -n 's/^[^ ]*: \(.*\): No such file or directory$/\1/p' "$part.said$1" | sed "s/: Cannot [a-z]*$//; s/^'\(.*\)'$/\1/" | tr '\n' ' ')
    if [ $r3 -gt 1 ] || [ "$1$r3" = find1 ]; then
        [ $r3 -le 2 ] && [ -n "$gone" ] && ! grep -qvE ': (No such file or directory|Exiting with failure status due to previous errors|File removed before we read it|File shrank by [0-9]+ bytes; padding with zeros|file changed as we read it|socket ignored)$' "$part.said$1"; r3=$?
    else r3=0; fi
    cat "$part.said$1" >&2; rm -f "$part.said$1"
    [ $r3 != 0 ] || [ -z "$gone" ] || say "gone while it was packed, and not in the tarball: ${gone% }"
    return $r3
}

# FILE's line of SHA256SUMS made anew, the other tarball's kept: it is large
sum() { # FILE
    ( cd "$OUT/pack" && s=SHA256SUMS-$HOST && { grep -v "  $1\$" "$s" 2>/dev/null; sha256sum "$1"; } > "$s.part$$" && mv "$s.part$$" "$s" )
}

# the parts of tarballs that a b200.sh cut short left in OUT/pack: this one's, and those of a process that has ended
no_parts() {
    for f in "$OUT/pack/"*"-$HOST"*.part*; do
        q=${f##*.part}; q=${q%%.*}
        [ "$q" != $$ ] && [ -d "/proc/$q" ] || rm -f "$f"
    done
}

pack_results() {
    mkdir -p "$OUT/pack"; no_parts
    part=$OUT/pack/b200-results-$HOST.tar.gz.part$$
    : >> "$OUT/b200.log"                            # so that there is something to pack
    names=$(ours); rest=$(others)
    # a person's file names are the terminal's alone: b200.log is sent
    [ -z "$rest" ] || echo "b200: in $OUT and not packed, being none of this script's: ${rest% }" >&2
    rest=$(unfollowed); [ -z "$rest" ] || say "links in $OUT that are not followed, and what they lead to not packed: ${rest% }"
    # shellcheck disable=SC2086
    redact $names
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    # each under the name of OUT's own directory, where a link leads
    tar_results() {
        top=$(cd "$OUT" && pwd -P) && cd "$top/.." && top=${top##*/} && set -- || return 2
        for n in $names; do set -- "$@" "$top/$n"; done
        small "$@" | packed tar czf "$part" --null --no-recursion -h -T -
    }
    GROWS=$part; bound 1800 tar_results; r2=$?; GROWS=
    [ $r2 = 0 ] && [ ! -f "$part.bad" ] &&
        mv "$part" "$OUT/pack/b200-results-$HOST.tar.gz" && sum "b200-results-$HOST.tar.gz" &&
        { say "results packed: $OUT/pack/b200-results-$HOST.tar.gz ($stamp)"; return 0; }
    rm -f "$part" "$part.bad"; say "packing the results failed: is OUT full? They are whole under $OUT"; return 1
}

pack_traces() {
    mkdir -p "$OUT/pack"; no_parts
    caps=$(cd "$OUT" && for n in $(ours); do [ ! -d "$n/cap" ] || ! leads "$n/cap" || echo "$n/cap"; done)
    [ -n "$caps" ] || { say "no traces to pack"; return 0; }
    if command -v zstd > /dev/null; then z="zstd -T0 -10"; ext=zst; else z="gzip"; ext=gz; fi
    part=$OUT/pack/b200-traces-$HOST.tar.$ext.part$$
    # shellcheck disable=SC2086
    tar_traces() { cd "$OUT" && { files $caps | packed tar cf - --null --no-recursion -h -T - || echo failed > "$part.bad"; } | $z > "$part" && [ ! -f "$part.bad" ]; }
    GROWS=$part; bound 1800 tar_traces; r2=$?; GROWS=
    [ $r2 = 0 ] && \
        mv "$part" "$OUT/pack/b200-traces-$HOST.tar.$ext" && \
        sum "b200-traces-$HOST.tar.$ext" && \
        { say "traces packed: $OUT/pack/b200-traces-$HOST.tar.$ext, $(du -h "$OUT/pack/b200-traces-$HOST.tar.$ext" | cut -f1)"; return 0; }
    rm -f "$part" "$part.bad"; say "packing the traces failed: is OUT full? They are whole in $OUT/*/cap"; return 1
}

# whether DIR, a model's in Hugging Face's cache, holds the weights of REVISION whole. huggingface_hub writes a file as
# blobs/ETAG.incomplete and puts its name in snapshots/COMMIT/ only once it is whole, so a snapshot of a download cut short
# is there and lacks files: every one the weights' index names must be, or, with no index, as many as their names say
# (`-of-00023`), or weights in one file. COMMIT is what refs/REVISION holds, or REVISION itself; with neither, for main,
# any. 124 when the file system does not answer
model_held() { # DIR REVISION
    bound 60 sh -c 'cd "$1" 2>/dev/null || exit 1
        c=$(cat "refs/$2" 2>/dev/null)
        [ -n "$c" ] || [ ! -d "snapshots/$2" ] || c=$2
        [ -n "$c" ] || [ "$2" != main ] || c="*"
        [ -n "$c" ] || exit 1
        for s in snapshots/$c; do
            for i in "$s/model.safetensors.index.json" "$s/pytorch_model.bin.index.json"; do
                [ -e "$i" ] || continue
                files=$(grep -oE "\"[^\"]+\.(safetensors|bin)\"" "$i" | tr -d "\"" | sort -u)
                [ -n "$files" ] || continue
                for f in $files; do [ -e "$s/$f" ] || continue 2; done
                exit 0
            done
            [ ! -e "$s/model.safetensors.index.json" ] && [ ! -e "$s/pytorch_model.bin.index.json" ] || continue
            parts=
            for f in "$s"/*-of-*.*; do
                [ -e "$f" ] || continue
                parts=1; of=${f##*-of-}; n=${of%%.*}
                while [ "$n" != "${n#0}" ]; do n=${n#0}; done
                set -- "${f%-*-of-*}"-*-of-"$of"
                [ $# != "$n" ] || exit 0
            done
            [ -z "$parts" ] || continue
            for f in "$s"/*.safetensors "$s"/*.bin "$s"/*.pt "$s"/*.pth "$s"/*.gguf; do [ ! -e "$f" ] || exit 0; done
        done
        exit 1' sh "$1" "$2"
}
# the GB of 10^9 of DIR's files that are whole, and of those begun: huggingface_hub fetches no whole one again, and goes on
# with one begun or not by its version (1.0 does, 2.9 begins again)
fetched() { # DIR
    bound 60 sh -c 'find -L "$1/blobs" -type f -printf "%s %f\n"; find "$1/snapshots" -type f -printf "%s %f\n"' sh "$1" 2>/dev/null |
        awk '/\.incomplete$/ {b += $1; next} {a += $1} END {printf "%d %d\n", a / 1e9, b / 1e9}'
}

# the checks that start nothing, every problem named; before every phase
checks() {
    bad=0
    kinds; numbers=$bad
    if [ -f "$ENVF" ]; then
        for v in $(sed -n 's/^[[:space:]]*\(export[[:space:]][[:space:]]*\)\{0,1\}\([A-Za-z_][A-Za-z_0-9]*\)=.*/\2/p' "$ENVF"); do
            case " $(echo $SETTINGS AEIOU_RSH PATH) " in *" $v "*) continue ;; esac
            case "$v" in HF_*|VLLM_*|LMCACHE_*|CUDA_*|NVIDIA_*|PYTHON*|*_proxy|*_PROXY) ;; *) say "check: warning: $ENVF sets $v, no setting of this script (they are listed at its top)" ;; esac
        done
    fi
    [ "$(id -u)" = 0 ] || fail "run as root (eBPF captures and aeiou run's dropping of caches need it), with this PATH and b200.env's directory as they are: sudo -E env PATH=\"\$PATH\" sh $KIT/b200.sh $cmd"
    tiers=1; [ -n "$G3_DIR" ] && is_dir "$G3_DIR" || { tiers=0; fail "G3_DIR is not a directory, or does not answer: give one on the node's local NVMe"; }
    [ -n "$G4_DIR" ] && is_dir "$G4_DIR" || { tiers=0; fail "G4_DIR is not a directory, or does not answer: give one on the shared file system"; }
    for g in "$G3_DIR" "$G4_DIR"; do
        [ -n "$g" ] && case "$OUT/" in "$g"/*) fail "OUT is under $g: the capture would trace its own writes" ;; esac
    done
    [ -z "$HOSTS" ] || [ -z "$RESULTS_SHARED" ] || is_dir "$RESULTS_SHARED" || fail "RESULTS_SHARED is not a directory, or does not answer: $RESULTS_SHARED"
    case "$G3_DIR$G4_DIR$OUT$AEIOU$RESULTS_SHARED${HF_HOME:-$HOME}$MODEL" in *[[:space:]]*) fail "white space in G3_DIR, G4_DIR, OUT, AEIOU, RESULTS_SHARED, HF_HOME, or MODEL: use paths without" ;; esac
    for t in curl tar awk timeout; do command -v $t > /dev/null || fail "$t is not on PATH"; done
    for t in aeiou aeiou-trace aeiou-launch; do [ -x "$BIN/$t" ] || fail "$BIN/$t not found: set AEIOU to the unpacked release"; done
    if [ -n "$HOSTS" ] && [ -x "$BIN/aeiou-launch" ]; then
        on=$(nodes 2>/dev/null | tr '\n' ' ')
        if [ -n "$on" ]; then
            say "check: HOSTS is $(echo $on | wc -w) nodes: ${on% }"
            ask=0                                   # only before the run across them, and as root, whose keys ssh will use
            case "$cmd" in check|all) [ "$SUITE" = 0 ] || [ -f "$OUT/suite/DONE" ] || ask=1 ;; suite) ask=1 ;; esac
            if [ $ask = 1 ] && [ -z "$RESULTS_SHARED" ]; then
                ask=0; say "check: warning: HOSTS without RESULTS_SHARED, a directory every host shares: the suite's run across nodes will be left out"
            fi
            [ "$DRY" != 1 ] && [ "$(id -u)" = 0 ] && [ -x "$BIN/aeiou" ] || ask=0
            # shellcheck disable=SC2086
            [ $ask = 0 ] || answer $on ||
                fail "HOSTS has nodes the suite cannot run on: ssh from here, as root, must reach each without a password, the same release at $AEIOU"
        else fail "HOSTS ($HOSTS): $(nodes 2>&1 | head -1)"; fi
    fi
    why=$(bound 900 "$PY" -c 'import vllm, lmcache, aeiou' 2>&1); imports=$?
    [ $imports = 0 ] || fail "$PY cannot import vllm, lmcache, and aeiou (the release's wheel): $(echo "$why" | tail -1)"
    command -v vllm > /dev/null && command -v lmcache > /dev/null || fail "vllm and lmcache are not on PATH (activate their environment)"
    hf=${HF_HOME:-$HOME/.cache/huggingface}; hub=${HF_HUB_CACHE:-$hf/hub}    # the models' place, a link or a disk of its own at times
    # HF_HOME may be on a shared file system
    repo=$hub/models--$(echo "$MODEL" | sed 's,/,--,g')
    rev=main; was=; for a in $VLLM_ARGS; do                 # the snapshot vLLM will be told to read
        case "$a" in --revision=*) rev=${a#*=} ;; esac
        [ "$was" != --revision ] || rev=$a
        was=$a
    done
    [ -d "$MODEL" ] || model_held "$repo" "$rev"; held=$?
    if [ $held = 124 ]; then fail "Hugging Face's cache, $hub, does not answer: set HF_HOME to one that does"
    elif [ $held != 0 ]; then
        token=${HF_TOKEN:-$(cat "$hf/token" 2>/dev/null)}   # given to curl on its standard input: no command line shows it
        code=$({ [ -z "$token" ] || printf 'header = "Authorization: Bearer %s"\n' "$token"; } |
            curl -K - -sL -m 30 -o /dev/null -w '%{http_code}' "${HF_ENDPOINT:-https://huggingface.co}/$MODEL/resolve/main/config.json")
        case "$code" in
            200) ;;
            401|403|404) fail "Hugging Face answers $code for $MODEL: set HF_TOKEN to a token with access to it, or HF_HOME to a cache that holds it" ;;
            *) say "check: warning: $MODEL is not whole in $hub, and Hugging Face was not reached ($code)" ;;
        esac
        at=$hub; while ! is_dir "$at" && [ "$at" != / ]; do at=$(dirname "$at"); done    # where vLLM will put it
        room=$(free_gb "$at")
        if ! bound 60 test -w "$at"; then fail "$MODEL is to be fetched into $hub, and $at cannot be written: set HF_HOME to a cache that can"
        else case "$MODEL" in */Llama-4-Scout-17B-16E-Instruct-FP8-dynamic)
            read -r have begun <<EOF
$(fetched "$repo")
EOF
            if [ $((room + have + begun)) -lt 115 ]; then
                fail "$MODEL, about 115 GB, is to be fetched into $hub, which has $room GB free and $have GB of it: set HF_HOME to a cache with the room"
            elif [ $((room + have)) -lt 115 ]; then
                say "check: warning: $hub has $room GB free, and of $MODEL's about 115 GB $have GB whole and $begun GB begun: room enough only if its download goes on with those"
            fi ;;
        esac; fi
    fi
    # the load's own parser on the flags it will be given, or it would refuse them with the engine loaded
    if [ $imports != 124 ] && bound 900 "$PY" -c 'import aeiou' 2>/dev/null; then
        # shellcheck disable=SC2086
        why=$(bound 900 "$PY" "$KIT/b200_load.py" compute --check --params $PARAMS $COMPUTE_ARGS -o /dev/null 2>&1) || fail "COMPUTE_ARGS ($COMPUTE_ARGS): $(echo "$why" | tail -1)"
        # the corpus itself is looked at where it will be read: one not done, or to be made anew, says nothing
        t=$OUT/corpus/trace.jsonl; [ -f "$OUT/corpus/DONE" ] && case "$cmd" in check|all|floor-corpus-*) ;; *) false ;; esac || t=$OUT/corpus/none
        for src in "" "--trace $t --main-prefix $CORPUS_PREFIX"; do
            [ -z "$src" ] || [ "$CORPUS" = 1 ] || continue
            [ -z "$src" ] || case "$CORPUS_PREFIX" in ""|*[!0-9]*) continue ;; esac      # named already, and no fault of LOAD_ARGS
            # shellcheck disable=SC2086
            why=$(bound 900 "$PY" "$KIT/b200_load.py" run --check --params $PARAMS --seed 1 $src $LOAD_ARGS -o /dev/null 2>&1) || {
                fail "LOAD_ARGS ($LOAD_ARGS)${src:+, on the corpus (CORPUS=0 goes without it)}: $(echo "$why" | tail -1)"; break; }
        done
    fi
    if command -v nvidia-smi > /dev/null; then
        gpus=$(bound 300 nvidia-smi --query-gpu=name --format=csv,noheader)
        n=$(echo "$gpus" | grep -c .)
        [ "$n" -ge 8 ] || fail "$n GPUs (nvidia-smi), the case needs 8"
        echo "$gpus" | grep -q B200 || say "check: warning: the GPUs are not B200s: $(echo "$gpus" | head -1)"
    else fail "nvidia-smi is not on PATH"; fi
    return $bad
}

# and those of `check` and `all`: the room, the node's facts, and a capture of `true`
check() {
    checks
    [ $numbers = 0 ] || return 1                    # what follows counts with them
    if [ $tiers = 1 ] && [ "$(bound 60 stat -c %d "$G3_DIR" 2>/dev/null)" = "$(bound 60 stat -c %d "$G4_DIR" 2>/dev/null)" ] && [ ! -f "$OUT/floor-g4-${SEEDS%% *}/DONE" ]; then
        say "check: warning: G3_DIR and G4_DIR are on one file system: floor-g4-${SEEDS%% *} would take one disk for both, and needs the room of both on it"
    fi
    # G3's room while a floor is to come, G4's while floor-g4 is: what only a done phase needs stops no other
    if [ $tiers = 1 ]; then
        takes "$G3_DIR" || fail "root cannot make a directory in G3_DIR ($G3_DIR)"
        [ -f "$OUT/floor-g4-${SEEDS%% *}/DONE" ] || takes "$G4_DIR" ||
            fail "root cannot make a directory in G4_DIR ($G4_DIR): an NFS export makes root nobody unless it says no_root_squash (its default is root_squash): export it so, or give a directory the user nobody may write in"
    fi
    next=; for f in $(floors); do [ -f "$OUT/$f/DONE" ] || case "$f" in floor-g4-*) next=$f; break ;; *) next=${next:-$f} ;; esac; done
    if [ -n "$next" ] && [ $tiers = 1 ]; then
        why=$(TRACE_GB=0; lacks "$next"); [ -z "$why" ] || fail "$why"
    fi
    engines=; [ -f "$OUT/compute/DONE" ] || engines=$PORT
    for f in $(floors); do [ -f "$OUT/$f/DONE" ] || engines="$PORT $SPORT $PROM"; done
    for p in $(listening $engines); do
        fail "something already listens on port $p, which the engine needs: end it, or set PORT (vLLM), SPORT (LMCache), or PROM (LMCache's HTTP server)"
    done
    [ -f "$OUT/compute/DONE" ] || { why=$(lacks compute); [ -z "$why" ] || fail "$why"; }
    mem=$(mem_gb)
    todo=0; for f in $(floors); do [ -f "$OUT/$f/DONE" ] || todo=1; done     # G2 is the floor runs'
    if [ $todo = 0 ]; then :
    elif awk -v m="$mem" -v g="$G2_GB" 'BEGIN {exit !(m < g)}'; then
        fail "$mem GB of memory may be used here (free on the host, or this container's limit), and LMCache takes $G2_GB for G2 (G2_GB, the case's)"
    elif awk -v m="$mem" -v g="$G2_GB" 'BEGIN {exit !(m < g + 100)}'; then
        say "check: warning: $mem GB of memory may be used here, G2 takes $G2_GB of it, and vLLM's processes and the load client need theirs beside it"
    fi
    [ $bad = 0 ] || return 1
    mkdir -p "$OUT/check"
    rm -rf "$OUT/check/DONE" "$OUT/check/cap"       # an earlier check's: a capture directory is new or empty
    {
        echo "host $HOST"; uname -a; date -u
        bound 900 "$PY" -c 'import vllm, lmcache, aeiou; print("vllm", vllm.__version__); print("lmcache", getattr(lmcache, "__version__", "?")); print("aeiou", getattr(aeiou, "__version__", "?"))'
        "$BIN/aeiou" --version; "$BIN/aeiou-trace" --version
        bound 300 nvidia-smi; bound 60 df -h "$G3_DIR" "$G4_DIR" "$OUT"; bound 60 findmnt -T "$G3_DIR"; bound 60 findmnt -T "$G4_DIR"
        bound 60 timedatectl 2>/dev/null; free -g; echo "memory that may be used: $mem GB of 2^30"; nproc
    } > "$OUT/check/node.txt" 2>&1
    grep -q '^vllm 0.30.0' "$OUT/check/node.txt" || say "check: warning: vLLM is not 0.30.0, the version the kit was written against"
    grep -q '^lmcache 0.5.5' "$OUT/check/node.txt" || say "check: warning: LMCache is not 0.5.5, the version the kit was written against"
    [ "$(free_gb "$OUT")" -ge "$(traces_need)" ] ||
        say "check: warning: OUT has $(free_gb "$OUT") GB free, the traces still to come need about $(traces_need): the floor runs past it will be skipped"
    why=; [ "$SUITE" = 0 ] || why=$(lacks suite | tr '\n' ' '); [ -z "$why" ] || say "check: warning: $why: the suite will be skipped"
    bound 60 mkdir -p "$G3"
    say "run: $BIN/aeiou-trace capture --source ebpf --root $G3 -o $OUT/check/cap -- true"
    bound 600 "$BIN/aeiou-trace" capture --source ebpf --root "$G3" -o "$OUT/check/cap" -- true || { say "check: an eBPF capture of true failed"; return 1; }
    date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/check/DONE"
    say "check: passed; the node's facts in $OUT/check/node.txt"
}

all() {
    if [ "$DRY" = 1 ]; then say "plan: the checks are left out (sh b200.sh check runs them)"
    else check || die "the checks failed: nothing started"; fi
    clock all
    [ "$CORPUS" = 1 ] && phase corpus 0.2 ph_corpus
    phase compute 1.0 ph_compute
    first=${SEEDS%% *}
    phase "floor-$first" 1.7 ph_floor "$first" fit g3
    [ "$CORPUS" = 1 ] && phase "floor-corpus-$first" 1.7 ph_floor "$first" corpus g3
    phase "floor-g4-$first" 1.7 ph_floor "$first" fit g4
    [ "$SUITE" = 0 ] || phase suite 2.0 ph_suite
    for s in $SEEDS; do [ "$s" = "$first" ] || phase "floor-$s" 1.7 ph_floor "$s" fit g3; done
    [ "$DRY" = 1 ] || work pack_traces || FAILED=1
    status
    outcome
}

# a floor's seed, the end of the phase's name, refused before anything starts when it is none
is_seed() { case "$1" in ""|*[!0-9]*) return 1 ;; esac; }
floor() { # SEED SOURCE MODE
    is_seed "$1" || { echo "b200.sh $cmd: a floor phase ends in its seed, a whole number: floor-2, floor-corpus-1, floor-g4-1" >&2; exit 2; }
    one "$cmd" 1.7 ph_floor "$@"
}

# a phase alone, by its name
one() { begin; checks || die "the checks failed: nothing started"; clock one; phase "$@"; outcome; }

status() {
    say "status after $(hours_used) h:"
    for d in "$OUT"/*/; do
        [ -d "$d" ] || continue
        n=$(basename "$d"); is_ours "$n" || continue
        if [ -f "$d/DONE" ]; then s=done; [ ! -f "$d/LEFT_OUT" ] || s="done, but: $(tr '\n' ' ' < "$d/LEFT_OUT")"; elif [ -f "$d/FAILED" ]; then s="FAILED ($(cat "$d/FAILED"))"
        elif [ -f "$d/SKIPPED" ]; then s="skipped: $(cat "$d/SKIPPED")"; else s="not finished"; fi
        case "$n" in try-*) s="an earlier try: $s" ;; esac
        printf '  %-18s %s\n' "$n" "$s" >&2
    done
}

cmd=${1:-}
[ $# -gt 0 ] && shift
[ "$cmd" = _stack ] || trap cut TERM INT HUP QUIT   # until `begin` sets its own; for `pack` and `stop`, this is it
[ "$cmd" != plan ] || DRY=1
case "$DRY" in 0|1) ;; *) echo "b200.sh: DRY is '$DRY': 1 to say what would run and run nothing, or 0" >&2; exit 2 ;; esac
if [ "$DRY" = 1 ]; then                             # nothing run, so nothing marked done in the real OUT
    OUT=$(mktemp -d) || exit 1
    trap 'rm -rf "$OUT"' EXIT
fi
case "$cmd" in
    _stack) stack "$@" ;;
    check) begin; check ;;
    all) begin; all ;;
    plan) [ -n "$G3_DIR" ] && [ -n "$G4_DIR" ] || { echo "b200.sh plan: G3_DIR and G4_DIR are not both set (b200.env)" >&2; exit 1; }
        bad=0; kinds; [ $bad = 0 ] || exit 1
        all ;;
    status) status ;;
    pack) pack_results; r=$?; pack_traces && exit $r ;;
    stop) stop ;;
    corpus) one corpus 0.2 ph_corpus ;;
    compute) one compute 1.0 ph_compute ;;
    floor-corpus-*) floor "${cmd#floor-corpus-}" corpus g3 ;;
    floor-g4-*) floor "${cmd#floor-g4-}" fit g4 ;;
    floor-*) floor "${cmd#floor-}" fit g3 ;;
    suite) one suite 2.0 ph_suite ;;
    *) sed -n '2,13p' "$0" >&2; exit 2 ;;
esac
