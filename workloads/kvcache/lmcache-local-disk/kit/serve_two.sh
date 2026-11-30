#!/bin/sh
# Two LMCache multi-process servers on one shared directory, each traced from its start, and an
# engine each: A on ports 5555 (server) and 8000 (vLLM), B on 5556 and 8001.
#   sh serve_two.sh OUT D4 [D3A D3B]   D4 the shared directory, each server's fs_native adapter on it;
#                                      with D3A and D3B a private adapter before it for A and for B
#   G4A_GB, G4B_GB (defaults 0.1, 0.15) each server's capacity of D4; L1_GB (0.15); KV_BYTES, the
#   engine's own KV pool, small so that it forgets (run 2: 80000000)
# OUT/cap-a and OUT/cap-b take the captures, OUT/*.log the logs, OUT/*.pid the processes to end
# (the engines first). Two captures at once on one host: the `alone` check is accepted. Needs
# lmcache, vllm, and aeiou-trace on PATH. The KV passes through shared memory (see serve_mp.sh).
# Then: python two_servers.py scenario 1|2 > OUT/scenario.log; python two_servers.py merge OUT d4 [d3a d3b]
set -u
OUT=$1; D4=$2; D3A=${3:-}; D3B=${4:-}
export LMCACHE_TRACK_USAGE=false DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=0 VLLM_USE_FLASHINFER_SAMPLER=0
adapter() { printf '{"type":"fs_native","base_path":"%s","max_capacity_gb":%s,"eviction":{"eviction_policy":"LRU"}}' "$1" "$2"; }
server() { # name port capacity-of-D4 private-directory http-port metrics-port
    roots="--root $D4"; l2=""
    if [ -n "$4" ]; then roots="--root $4 $roots"; l2="--l2-adapter $(adapter "$4" 1)"; fi
    aeiou-trace capture --source strace --accept alone $roots -o "$OUT/cap-$1" -- lmcache server --host localhost --port "$2" \
        --http-host 127.0.0.1 --http-port "$5" --prometheus-port "$6" --chunk-size 256 \
        --supported-transfer-mode engine_driven --shm-name "aeiou_kv_$1" --l1-size-gb "${L1_GB:-0.15}" --eviction-policy LRU \
        $l2 --l2-adapter "$(adapter "$D4" "$3")" > "$OUT/server-$1.log" 2>&1 &
    echo $! > "$OUT/server-$1.pid"
}
engine() { # name port server-port
    LMCACHE_MP_TRANSFER_MODE=engine_driven vllm serve Qwen/Qwen2.5-0.5B-Instruct --port "$2" --max-model-len 4096 \
        --gpu-memory-utilization 0.35 ${KV_BYTES:+--kv-cache-memory-bytes $KV_BYTES} \
        --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"tcp://localhost","lmcache.mp.port":'"$3"'}}' > "$OUT/vllm-$1.log" 2>&1 &
    echo $! > "$OUT/vllm-$1.pid"
}
server a 5555 "${G4A_GB:-0.1}" "$D3A" 9555 9655
server b 5556 "${G4B_GB:-0.15}" "$D3B" 9556 9656
sleep 25
engine a 8000 5555
sleep 60          # one engine's start at a time on one GPU
engine b 8001 5556
wait
