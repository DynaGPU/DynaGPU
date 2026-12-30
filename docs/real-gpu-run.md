# First Run of the Product on a Real GPU

_Run 2026-12-30 on one NVIDIA H100, driver 615.71.10. Covers the node agent, the production helper library, the conformance and soak tests, and the Kubernetes path. One GPU only: nothing about apps on several GPUs was run. Raw outputs: [`results/2026-12-30-h100`](results/2026-12-30-h100)._

## Summary

**The product does on a real GPU what it did on the fake driver.** Shares came out within 0.3 points of what was asked in every run, the apps went back to equal turns within a millisecond of the agent being killed, and the whole Kubernetes path worked with real GPU pods. The driver logged no error (no Xid) all day.

One result matters for anyone using it: **a share only holds while the app keeps the GPU busy.** A PyTorch loop that waits for the GPU every 16 steps got exactly 50% with a share of 70. The spike saw the same effect on an L40S, but smaller (66.7%). See [Apps that wait](#apps-that-wait).

This was also the first run on driver branch 615, which the spike never touched.

## Setup

| Item | Value |
| --- | --- |
| Machine | Nebius `gpu-h100-sxm`, preset `1gpu-16vcpu-200gb` (no L40S capacity that day) |
| GPU | 1 × NVIDIA H100 80GB HBM3 |
| Driver | 615.71.10, open kernel module |
| Helper library | Built against the 615.71.10 headers |
| CUDA | 13.4 |
| OS, kernel | Ubuntu 24.04.5, 7.0.0-1025-nvidia |
| PyTorch | 2.16.0+cu132 |
| Kubernetes | k3s v1.37.4, containerd 2.3.8, NVIDIA Container Toolkit 1.20.2 |
| Code | Branch `feat/hardening` (Stages 1–5, 7, 8 and 9) |

The workload `w1_busy` is the spike's: back-to-back CUDA kernels of fixed size, counted per second. Each run measured 20 s after a 5 s warm-up unless noted.

## Shares

Agent from a configuration file, apps started by hand with the helper loaded. One app alone did 9,708 kernels/s.

| Shares asked | Measured | Total kernels/s |
| --- | --- | --- |
| None (no agent, no helper) | 50.0% / 50.0% | 9,042 |
| 70 / 30 | 70.1% / 29.9% | 9,602 |
| 90 / 10 | 90.0% / 10.0% | 9,701 |
| 50 / 50 | 50.0% / 50.0% | 9,458 |
| 20 / 80 | 20.0% / 80.0% | 9,648 |
| 60 / 30 / 10 | 60.0% / 30.0% / 10.0% | 9,680 |
| 70 / 30, plus one app with no share | 62.2% / 26.6% / 11.2% | 9,560 |

- **Total work went up, not down.** With the GPU's default 2 ms turns two apps lost 7% of one app's speed to switching. With DynaGPU's longer turns they lost 0–3%.
- **The app with no share took 11.2%.** It keeps its 2 ms turn next to turns of 11.667 ms and 5 ms, which works out to 10.7%. This is the behaviour [Running the Node Agent](agent.md#how-shares-become-turns) warns about.

`dgctl status` showed each app with its turn in force, and exited 0.

## When the agent goes away

| What was done | Result |
| --- | --- |
| Agent killed (`kill -9`) during a 90 / 10 run | The helper let go 0.5 ms after the connection closed. The 12 s measured afterwards: 50.0% / 50.0% |
| Agent killed, a new agent started 2 s later | Both apps registered again by themselves. Measured afterwards: 90.0% / 10.0% |
| `helm uninstall` while two pods ran at 70 / 30 | Measured afterwards: 50.0% / 50.0% |

## Conformance tests

[The conformance tests](conformance.md) in real-GPU mode, with a PyTorch app as the workload: **11 passed, 1 skipped** (`GPUsHaveDifferentNames` needs two GPUs). 20 s in all.

The first try failed every test. The command in the doc gave the app's path relative to the repository, but the test runs in the package's directory, so the app never started. The doc now uses a full path.

## Soak test

[The soak test](soak.md) with `w1_busy` as the app, on the real driver:

| Run | Apps started | Agent killed or stopped | Result |
| --- | --- | --- | --- |
| 3 minutes, agent killed at random | 1,017 | 402 | Pass |
| 30 minutes, one agent throughout | 10,480 | 0 | Pass. Goroutines 13 to 13, open files 9 to 9, memory 28.4 to 33.6 MB |

In the 30-minute run, 7 of 13,576 control calls took over 50 ms. That is the slow driver call the spike saw; its cause is still not known. The agent's memory rose by 5 MB, the same as in 4 minutes on the fake driver, so it does not look like growth with time, but 30 minutes cannot settle that.

## Kubernetes

A one-node k3s cluster on the same machine. The chart was installed as [Installing DynaGPU on Kubernetes](install.md) says, with the image built for driver 615.71.10. The pods ran `w1_busy` on the real GPU through the `nvidia` runtime class.

**The DRA driver was still the test's own** (`test/cluster/dradriver`): it publishes one GPU with `compute` capacity and does nothing else. The pods got the GPU from the NVIDIA runtime, not from the DRA driver. So the claim, the scheduler's allocation, NRI, the helper and the GPU were real, and the DRA driver was a stand-in.

| Step | Result |
| --- | --- |
| Agent starts | `NVIDIA driver version=615.71.10 support=compatible`, `enforcing shares level=full`, `connected to the container runtime` |
| Two pods with claims of 70 and 30 | Helper added to both containers. 69.9% / 30.1% over 50 s |
| `dgctl status` in the agent's pod | Both pods listed by name with their claims, turns in force, exit 0 |
| Claim status | Both claims `True Enforced level full; share 70 …` and `… share 30 …` |
| `helm uninstall` during a run | 50.0% / 50.0% afterwards; the pods kept running |

One mistake of mine is worth knowing about. My first manifest asked for `compute` and no `memory`. The test driver's default for memory is the whole GPU, so the first claim took all of it and the second pod stayed `Pending` until the first ended. With both amounts in the claim the pods ran together. A DRA driver that publishes several capacities needs a request for each, or a default that leaves room.

## Apps that wait

Two PyTorch apps (`torch_matmul.py`, 4096×4096 FP16 matrix multiplies), shares 70 and 30, 26 s measured:

| How the app runs | Measured | Total matmuls/s |
| --- | --- | --- |
| Never idle (`--sync-every 0`) | 70.3% / 29.7% | 4,629 |
| Waits for the GPU every 16 multiplies, no agent | 50.0% / 50.0% | 4,257 |
| Waits for the GPU every 16 multiplies, shares 70 / 30 | **50.0% / 50.0%** | 4,625 |

In the last row the agent reported both turns in force, and they were. On an H100, 16 multiplies take about 3.5 ms, less than either app's turn (11.667 ms and 5 ms). Each app finishes its batch, has nothing queued while it waits, and the GPU moves on to the other app. The two apps simply take turns one batch at a time, whatever their turn lengths are.

- **This is the known limit, at its worst.** The spike measured 66.7% for the same script on an L40S, where a batch takes about 10 ms. The faster the GPU, the more often an app runs out of queued work inside its turn.
- **Many real apps behave like this.** A training loop that reads a loss every step, or a server that waits for each answer, waits for the GPU far more often than every 16 operations.
- **Nothing in the product corrects it yet.** Stage 6 of [the plan](plan.md) (measure each app's GPU time and adjust) is the planned answer, and it is not built.
- **`dgctl` and the claim status say "ok" throughout,** because they report whether the turn is in force, not what the app got. Until Stage 6 there is no place where a user would see the shortfall.

## Problems found

| Problem | Where | State |
| --- | --- | --- |
| Conformance doc gave a relative path that cannot work | `docs/conformance.md`, `docs/soak.md` | Fixed |
| `TestFork` failed once on the fake driver while the machine was compiling and installing packages at the same time; the helper's log shows the fake app taking about a second per step. Passed 9 of 9 on the quiet machine | `shim/test/e2e` | Not fixed. A slow-machine flake in the test, not seen with real apps |
| The agent logs the `NVIDIA driver` line twice at start | `cmd/agent/main.go` and the engine both probe | Not fixed, harmless |
| Shares do not hold for apps that wait for the GPU, and nothing reports it | See above | Needs Stage 6 |

## Not covered by this run

- **Several GPUs.** The machine had one. Multi-GPU switching (`"multiGPU": "align"`), the two-GPU conformance test and NCCL have still never run with the product on real hardware.
- **A real DRA driver.**
- **A soak for days.** 30 minutes says nothing about slow leaks.
- **L40S and other drivers with the product.** The spike covered them with its own helper.
- **Inference servers** such as vLLM.
- **The Grafana dashboard.** The metrics were served; nobody looked at the dashboard.
