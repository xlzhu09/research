# Start vLLM (NVFP4) inside WSL2 Ubuntu on port 8001, reusing D:\hf_cache
param(
    [string]$Model = "AxionML/Qwen3.5-4B-NVFP4",
    [string]$Quantization = "modelopt_fp4",
    [int]$Port = 8001
)

$cmd = "export HF_HOME=/mnt/d/hf_cache; /root/vllm-server/.venv/bin/vllm serve $Model --quantization $Quantization --host 0.0.0.0 --port $Port --gpu-memory-utilization 0.80 --max-model-len 32768 --max-num-seqs 16 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3"
wsl -d Ubuntu -u root -- bash -lc $cmd
