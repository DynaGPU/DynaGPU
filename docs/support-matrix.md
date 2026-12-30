# What DynaGPU Has Been Tested On

_Written 2026-12-30. Covers item 47 of [the plan](plan.md). Every row comes from a results file in [`spike/results`](../spike/results) or from a test in this repository._

## Summary

Two different things have been tested, and they must not be confused:

- **The method** was measured on real GPUs in the spike, with the spike's own helper library and Python scripts in place of the agent.
- **The product** (the node agent, the production helper library, the Kubernetes parts) runs in CI against a fake driver and a kind cluster with a fake GPU. It has run on a real GPU once: one H100, one day.

So the only combination supported in the sense of "we ran the product on it" is the one row in [The product, on a real GPU](#the-product-on-a-real-gpu). The other tables say what is known about the rest.

## The product, on a real GPU

| GPU | Driver | CUDA | What ran | Result |
| --- | --- | --- | --- | --- |
| 1 × H100 80GB HBM3 | 615.71.10 open | 13.4 | Shares from 90:10 to 60:30:10; agent killed and restarted; conformance tests; soak for 30 minutes; Kubernetes 1.37 (k3s, containerd 2.3) with real GPU pods, claim status, uninstall | Pass. Shares do not hold for apps that wait for the GPU often ([First Run of the Product on a Real GPU](real-gpu-run.md)) |

Not run with the product: more than one GPU, any other GPU model, any other driver, a real DRA driver.

## The method, on real GPUs

| GPU | Driver | CUDA | What ran | Result |
| --- | --- | --- | --- | --- |
| 1 × L40S | 610.57.04 open | 13.3 | Weighted shares up to 95:5; CUDA graphs; 33 ms kernels; 2 × 10,000 pause cycles | Pass ([week 1](../spike/results/week1.md), [week 2](../spike/results/week2.md)) |
| 2 × L40S, no NVLink | 610.57.04 open | 13.3 | Hard caps; safety lease; NCCL on 2 GPUs with 600 pause cycles; both GPUs switched together | Pass, with limits ([week 3](../spike/results/week3.md)) |
| 2 × L40S | 535.309.01, 570.211.01, 580.196.07 | 12.8 and 13.3 | Find the queues, set and read back a turn, a 7:3 split, 1,000 pause cycles | Pass ([week 3, E12](../spike/results/week3.md#e12-driver-versions)) |
| 1 × H100 80GB SXM | 610.57.04 open | 13.3 | 70/30 splits and caps with short kernels, CUDA graphs and 38 ms kernels; with HAMi-core in the same app | Pass ([comparison](../spike/results/hami-comparison.md)) |

Frameworks that ran: plain CUDA programs, PyTorch 2.11, 2.15 and 2.16 (matmul loops), NCCL 2.30.7 through `torchrun`.

## Driver versions

| Driver branch | Status | What that means in the agent |
| --- | --- | --- |
| 535, 570, 580, 610 | Ran on a GPU in the spike | Enforces |
| 615 | The product ran on a GPU | Enforces. Its log still says `support=compatible` |
| Other branches from 535 to 620 | Headers checked: every number and layout the helper uses is identical in the 15 versions looked at. Not run | Enforces. Its log says `support=compatible`, not `verified` |
| Below 535, above 620 | Not checked. 525 has the same layouts but was not run | Enforces nothing on the node and says why. `allowUntestedDriver` overrides this |

A helper library built for one driver version has not been tested on another: every real run built it against the running driver's headers. The layouts say it should work from 535 to 620.

## The product, without a GPU

These run on every change.

| What | How it is tested | Where |
| --- | --- | --- |
| Helper library | A fake driver that answers the driver calls a CUDA app makes | `make shim-test`, CI |
| Node agent with the helper | Fake apps on the fake driver: 70/30, restarts, the lease, two GPUs | `go test ./...`, CI |
| Backend promises | [Conformance tests](conformance.md) | CI |
| Kubernetes: claims, NRI, Helm chart | kind with Kubernetes 1.37, containerd with NRI, a DRA driver for a GPU that does not exist | `test/cluster/run.sh`, CI |
| Long runs with apps coming and going | [Soak test](soak.md), minutes not days | By hand |

## Not tested at all

- Any GPU other than L40S and H100: no A100, no consumer cards, no older generations.
- MIG, MPS, and GPUs passed through to virtual machines.
- More than 2 GPUs, and NVLink.
- A real DRA driver. The cluster test uses its own.
- CRI-O. SELinux in enforcing mode. Images built on musl.
- Inference servers such as vLLM and TensorRT-LLM. The CUDA-graph results are from a test program.
- Kubernetes 1.36. The cluster test runs 1.37.
- ARM.
