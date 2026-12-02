## vLLM Architecture Map API
### Step 1: Build (one-time)
```
  cd ~/vllm_arch_map/agents/vllm_arch_map
  sudo docker build -f Containerfile.nvidia -t arch-map-api .
```
### Step 2: Run the container
```
  sudo docker run -d --rm \
    --name arch-map-api \
    --user 0 \
    --runtime nvidia \
    --gpus '"device=3"' \
    --ipc=host \
    --cap-add=SYS_ADMIN \
    -p 8080:8080 \
    -v ~/vllm_arch_map/out:/work/out \
    -v ~/.cache/huggingface:/work/.cache/huggingface \
    -e HF_HOME=/work/.cache/huggingface \
    arch-map-api
```
### Step 3: Submit a job
```
  curl -s -X POST localhost:8080/jobs/ab-regression \
    -H 'Content-Type: application/json' \
    -d '{}' | python3 -m json.tool
```
### Step 4: Monitor
```
  # Status
  curl -s localhost:8080/jobs/<job_id> | python3 -m json.tool

  # Tail logs
  watch -n 5 'curl -s localhost:8080/jobs/<job_id>/logs?tail=20'

  # Download traces when done
  curl -OJ localhost:8080/jobs/<job_id>/trace
```