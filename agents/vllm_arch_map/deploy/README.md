# OpenShift deployment

This Kustomize bundle deploys the profiling REST API in `kernel-smith`.
An administrator must install the cluster-scoped `arch-map-profiler` SCC.
The SCC permits UID 0 and `SYS_ADMIN` only through a RoleBinding for the
dedicated `arch-map-api` service account; it does not permit privileged
containers, host namespaces, host ports, or host filesystem mounts. The
namespace allows the privileged Pod Security standard because `SYS_ADMIN`
exceeds baseline; the SCC supplies the narrower admission restrictions.
The application does not mount a Kubernetes API token.

> **Security notes:**
>
> - **No authentication** — the Route exposes the API without auth. Anyone
>   with the URL can submit GPU jobs. Do not deploy on shared clusters
>   without adding authentication (e.g. OAuth proxy or network policy).
> - **No TLS** — the Route serves plaintext HTTP. Add `tls.termination: edge`
>   for production use.
> - **Elevated privileges** — the container runs as UID 0 with `SYS_ADMIN`.
>   This is intentionally required by Nsight Compute (NCU) for GPU kernel
>   profiling. The dedicated SCC restricts this to the `arch-map-api` service
>   account only.

Before deploying:

- Set `data.API_IMAGE` in `configmap.yaml` to a published image accessible to
  the cluster. Kustomize copies this value into the Deployment.
- Provide `secret.quay.yaml` in this directory as a Kubernetes
  `kubernetes.io/dockerconfigjson` Secret named
  `kernel-smith-vllm-arch-map-pull-secret`. Kustomize includes it and the
  Deployment references it through `imagePullSecrets`. The credential file is
  ignored by Git and must be supplied separately on each checkout. Do not
  commit rendered manifests containing its data.
- Choose a model and backend pair in `ab-config.yaml` supported by the GPU
  hardware. The supplied NVFP4 / `flashinfer_b12x` example requires compatible
  Blackwell hardware (the b12x backend targets SM120+).
- Ensure a GPU node has capacity for one `nvidia.com/gpu`, 2 CPU cores, and
  16 GiB requested system memory. The Deployment tolerates the standard
  `nvidia.com/gpu:NoSchedule` taint.

From the repository root, the deployment command is:

```bash
oc apply -k agents/vllm_arch_map/deploy/
```

`AB_CONFIG` is mounted read-only from a ConfigMap. Change defaults through the
ConfigMap; the API's `POST /config` endpoint cannot write this mount. Job outputs
use `emptyDir` and are lost when the Pod is replaced.

## Operations playbook

### Build & push image (only when Python code changes)

The Containerfile clones from GitHub at build time, so push code changes first.

```bash
git add -A && git commit -m "your message" && git push

cd agents/vllm_arch_map
podman build -f Containerfile.nvidia -t quay.io/kernel-smith/agent/vllm-arch-map/vllm-arch-map:latest .
podman login quay.io
podman push quay.io/kernel-smith/agent/vllm-arch-map/vllm-arch-map:latest
```

### Deploy

```bash
oc apply -k agents/vllm_arch_map/deploy/
oc rollout status deployment/arch-map-api -n kernel-smith --timeout=15m
```

### Verify health

```bash
curl -s http://$(oc get route arch-map-api -n kernel-smith -o jsonpath='{.spec.host}')/health | python3 -m json.tool
```

Confirm `python_exists: true` and `script_exists: true`.

### Pause DCGM (required for NCU profiling)

DCGM holds the GPU profiling hardware and blocks NCU. Pause it on the node
running your pod before submitting a job with `"ncu": true`.

```bash
# Find your pod's node
oc get pod -n kernel-smith -l app=arch-map-api -o wide

# Find the DCGM pod on that same node
oc get pods -n nvidia-gpu-operator -l app=nvidia-dcgm -o wide

# Pause profiling on the matching DCGM pod
oc exec -n nvidia-gpu-operator <dcgm-pod-on-your-node> -- dcgmi profile --pause
```

### Submit a job

```bash
HOST=$(oc get route arch-map-api -n kernel-smith -o jsonpath='{.spec.host}')

curl -s -X POST http://$HOST/jobs/ab-regression \
  -H 'Content-Type: application/json' \
  -d '{}' | python3 -m json.tool
```

### Monitor

```bash
# Check job status
curl -s http://$HOST/jobs/<job_id> | python3 -m json.tool

# Tail logs live from the pod
oc exec -n kernel-smith deployment/arch-map-api -- tail -f /work/out/<job_id>/runner.log

# Or via API (last 20 lines)
curl -s "http://$HOST/jobs/<job_id>/logs?tail=20"
```

### Update config (no rebuild needed)

`ab-config.yaml` and `configmap.yaml` are applied at deploy time, not baked
into the image. Edit them locally, then:

```bash
oc apply -f agents/vllm_arch_map/deploy/ab-config.yaml
oc apply -f agents/vllm_arch_map/deploy/configmap.yaml
oc rollout restart deployment/arch-map-api -n kernel-smith
```

### Tear down

```bash
# Resume DCGM profiling first
oc exec -n nvidia-gpu-operator <dcgm-pod> -- dcgmi profile --resume

# Delete all resources
oc delete -k agents/vllm_arch_map/deploy/
```

### Notes

- Use `http://` not `https://` — the route has no TLS configured.
- Job outputs are on `emptyDir` — they are lost when the pod is replaced.
- The image uses `imagePullPolicy: Always`, so a rollout restart pulls the
  latest tag.
- DCGM pause only lasts until the DCGM pod restarts — if the node reboots,
  pause again.
