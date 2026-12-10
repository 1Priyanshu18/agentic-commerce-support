# Starts Postgres (port 5432) and Qwen on vLLM (port 8000) inside a Kaggle notebook.
set -e

apt-get update -qq
apt-get install -y -qq postgresql-common > /dev/null
/usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y > /dev/null
apt-get install -y -qq postgresql-16 postgresql-16-pgvector > /dev/null
service postgresql start
su postgres -c "psql -qc \"create role support superuser login password 'support'\""
su postgres -c "createdb -O support support"

# vLLM brings its own torch, so it gets its own environment
pip install -q uv
uv venv -q --python 3.12 /kaggle/temp/vllm
uv pip install -q --python /kaggle/temp/vllm/bin/python --torch-backend=auto vllm
CUDA_VISIBLE_DEVICES=0 nohup /kaggle/temp/vllm/bin/vllm serve Qwen/Qwen3-8B-AWQ \
    --dtype half --max-model-len 8192 --gpu-memory-utilization 0.9 \
    --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching \
    > /kaggle/working/vllm.log 2>&1 &
vllm_pid=$!

for _ in $(seq 120); do
    curl -sf 127.0.0.1:8000/health > /dev/null && echo "vLLM is up" && exit 0
    kill -0 $vllm_pid 2> /dev/null || break
    sleep 10
done
echo "vLLM did not start"
tail -50 /kaggle/working/vllm.log
exit 1
