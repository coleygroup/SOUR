# Launch settings shared by the pipeline scripts: NPROC_PER_NODE local GPUs (default 1) and WORKERS CPU processes
# (default 16).
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
WORKERS=${WORKERS:-16}

# Distributed training on NPROC_PER_NODE local GPUs.
launch() {
  torchrun --standalone --nproc-per-node "$NPROC_PER_NODE" "$@"
}

# Run a sharded command once per local GPU (--shard i --num-shards NPROC_PER_NODE) and wait for every shard.
each_gpu() {
  local devices pids=() i
  IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NPROC_PER_NODE - 1)))}"
  if (( ${#devices[@]} < NPROC_PER_NODE )); then
    echo "NPROC_PER_NODE=$NPROC_PER_NODE exceeds CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
    return 1
  fi
  for ((i = 0; i < NPROC_PER_NODE; i++)); do
    CUDA_VISIBLE_DEVICES=${devices[i]} "$@" --shard "$i" --num-shards "$NPROC_PER_NODE" &
    pids+=($!)
  done
  for i in "${pids[@]}"; do wait "$i"; done
}
