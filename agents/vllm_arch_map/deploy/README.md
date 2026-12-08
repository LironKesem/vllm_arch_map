# OpenShift deployment

This Kustomize bundle deploys the profiling REST API in `kernel-smith`.
An administrator must install the cluster-scoped `arch-map-profiler` SCC.
The SCC permits UID 0 and `SYS_ADMIN` only through a RoleBinding for the
dedicated `arch-map-api` service account; it does not permit privileged
containers, host namespaces, host ports, or host filesystem mounts. The
namespace allows the privileged Pod Security standard because `SYS_ADMIN`
exceeds baseline; the SCC supplies the narrower admission restrictions.
The application does not mount a Kubernetes API token.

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
oc --kubeconfig="$HOME/.kube/config.ryan" apply -k agents/vllm_arch_map/deploy/
```

`AB_CONFIG` is mounted read-only from a ConfigMap. Change defaults through the
ConfigMap; the API's `POST /config` endpoint cannot write this mount. Job outputs
use `emptyDir` and are lost when the Pod is replaced. The Route exposes an API
without built-in authentication or TLS in this bundle.

## Dry-run validation: December 8, 2026

Validated against OpenShift **4.21.18** using `$HOME/.kube/config.ryan`.
No cluster resources or permission grants were created or changed.

| Check | Result |
|---|---|
| Kustomize rendering and embedded benchmark JSON | Passed |
| Consistent namespaces and RoleBinding service-account references | Passed |
| Strict server-side validation | Passed for all 10 non-Secret resources in the updated 11-resource bundle, with namespace substitution described below |
| Quay pull Secret | Locally parsed and reference checked; real credential data was excluded from cluster dry runs |
| Pod template server-side dry run | Passed as the invoking user, using an existing service account |
| Dedicated service account admission through the new SCC | Requires installation; cannot be established by this dry run |
| GPU scheduling prerequisites | GPU resources present; missing toleration fixed |
| Authenticated image lookup | Passed for `quay.io/kernel-smith/agent/vllm-arch-map/vllm-arch-map:latest` using the supplied Quay credentials; platform `linux/amd64`, digest `sha256:b46ea8a01dedb8590fb6af34c708f4355d8625848288561ec4bede334feca048` |
| Default workload compatibility | Cluster GPUs are NVIDIA L4/L40S; replace the Blackwell-specific backend/model example or use compatible hardware |

The original bundle referenced two nonexistent namespaces: `kernel-smith` and
`vllm-arch-map`. All resources now target `kernel-smith`, and Kustomize enforces
the namespace consistently. The original default service account was not
allowed by any SCC capable of admitting the Pod; the bundle now includes a
dedicated service account, SCC, Role, and RoleBinding.

Because `kernel-smith` does not exist, a single `apply --dry-run=server -k ...`
cannot validate its namespaced resources: dry-running the Namespace does not
persist it for subsequent requests. Validation therefore submitted the Namespace
separately, then submitted temporary rendered copies of the remaining resources
in the existing `default` namespace. RoleBinding subject namespaces were adjusted
in those temporary copies. Repository manifests still target `kernel-smith`.

The Pod check substituted the existing `default` service account because the
new account was also not persisted. Its subject review returned `ALLOWED BY:
<none>` for that existing account, demonstrating why a successful Pod dry run
under the invoking user's privileges does not establish controller admission.
The new SCC and RBAC passed API validation individually; their combined admission
behavior must be checked after installation in the target namespace.

The supplied Quay credentials were used only for read-only registry lookups.
Automatic approval review rejected submitting the real Secret to the cluster
even in a dry run, because authorization covered Quay access. The repeated
cluster dry run excludes the Secret entirely; local checks confirm its type,
decoded Docker configuration, namespace, and Deployment reference. No registry
credentials were installed on the cluster.

Once the namespace and security resources actually exist, validation can use:

```bash
oc --kubeconfig="$HOME/.kube/config.ryan" apply \
  --dry-run=server --validate=strict -k agents/vllm_arch_map/deploy/
oc --kubeconfig="$HOME/.kube/config.ryan" get deployment arch-map-api \
  -n kernel-smith -o json | \
  oc --kubeconfig="$HOME/.kube/config.ryan" adm policy scc-subject-review \
    -n kernel-smith -z arch-map-api -f -
```

A dry run does not pull the image, start the API, schedule a GPU, test profiling
permissions on the host driver, or execute a benchmark. Registry access is now
verified, but the hardware finding and service-account admission checks above
prevent claiming this bundle is ready to run on the tested cluster unchanged.
