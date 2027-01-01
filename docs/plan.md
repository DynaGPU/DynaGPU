# DynaGPU: detailed plan from spike to release

**Goal:** each app sharing an NVIDIA GPU on Kubernetes gets the GPU time it was promised, including CUDA graphs and long kernels, where HAMi-core's launch throttling fails.

**Where things stand, 2027-01-01.** Stages 0 to 9 are built, with these gaps:

- **Stage 6:** hard limits and priority are built ([limits](limits.md), [priority](priority.md)). GPU time per app (item 34) is not: no usable method was found in the driver. The share top-up (item 35) is done through limits. Priority latency (item 39) is not yet measured on a GPU.
- **Stage 8:** built, never run on real GPUs (item 44).
- **Stage 9:** the soak for days and the slow-call cause (item 48) are open. Items 50 and 51 are not planned: the project is for its author's own use. Item 52 waits for another vendor's hardware.
- **Run on real hardware so far:** one H100, driver 615.71.10 ([first run](real-gpu-run.md), [limits](limits.md)).

The rest of this page is the plan as first written. "HAMi" in it is history: DynaGPU is a separate project, and no results go to HAMi.

**Starting point:** Stage 0 (spike E1 to E12 and the HAMi-core comparison) is done. The code today is a C shim, a probe and Python scripts. Nothing Kubernetes-side exists.

**Facts from the spike that shape every stage:**
- The driver refuses control from outside the app. So the **agent decides and the shim applies**, over a Unix socket.
- Pause uses `DISABLE_CHANNELS` (about 0.4 ms). `GPFIFO_SCHEDULE` returns OK but does nothing.
- Minimum turn is 5 ms. Control calls can sometimes take 200 ms, so the lease stays at about 1 s.
- NVML per-app usage is unreliable here, so the agent needs its own accounting.
- One shim build covers drivers 535 to 620.

## Stage 1: project foundations
1. Decide the final name and check it (best-practices doc flags "DynaGPU" as close to Dynamia and others).
2. Add `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `GOVERNANCE.md`, DCO sign-off.
3. Create the Go module and layout: `cmd/agent`, `cmd/nri-plugin`, `pkg/core`, `pkg/backend/nvidia`, `shim/`.
4. Set up CI: build, lint, unit tests, and a build of the C shim. Protect `main`.
5. Send the comparison results to the HAMi maintainers privately, before more code is written.

**Done when:** an empty agent binary builds in CI and HAMi maintainers have seen the results.

## Stage 2: production shim (C)
6. Move the spike shim to `shim/` and split it: driver-call tracking, socket protocol, lease.
7. Freeze a small versioned protocol: `register`, `ts`, `pause`, `resume`, `hb`, `usage`, `dump`.
8. On start, connect to the agent socket and register with pid, GPU, channel group, pod and claim tags.
9. Keep the fixes already found: track subdevices per client and per GPU, handle freed contexts, clear reused slots.
10. Keep overriding CUDA's own 2048 µs timeslice, and only touch the compute group (engine type 1).
11. Lease inside the shim: with no heartbeat for about 1 s, resume and reset the turn.
12. Start-up check: set a timeslice, read it back, and refuse to enforce if they differ.
13. Fail open: if anything in the shim fails, the app must still start and run normally.
14. Tests: context create and free loops, `cudaDeviceReset`, fork, many threads, app exit while paused.

**Done when:** all spike tests pass with the new shim, and 10,000 pause cycles still give identical results.

## Stage 3: core and NVIDIA backend (Go)
15. Write the `Backend` interface and `Capabilities` from the vendor design doc first.
16. Write a fake backend so the core can be tested with no GPU.
17. NVIDIA backend: speaks the shim protocol; holds the tested-driver list; reports "unsupported" on an unknown driver.
18. Turn planner: shares to turn lengths, 5 ms minimum, the cycle grows when a share is small.
19. Unit-test the planner with a table of cases: 70/30, 95/5, ten apps at 10%, one app alone, shares over 100.

**Done when:** the planner tests pass and the core imports no vendor code.

## Stage 4: node agent, shares only
20. Registration server on a Unix socket; track apps as they start, stop and crash.
21. Enforcer: push turn lengths on every change, with timeouts that allow for 200 ms calls.
22. Heartbeat loop to renew each shim's lease.
23. Restart recovery: shims reconnect and the agent re-applies the settings.
24. Take shares from a local config file at this stage, so it can be tested without Kubernetes.
25. Test on one GPU machine: 70/30 and 90/10 with short kernels, graphs, long kernels and PyTorch.
26. Kill the agent in the middle of a run and check apps return to normal in about 1 s.

**Done when:** shares hold within 1 point in all four workloads on L40S and H100, with no Kubernetes.

## Stage 5: Kubernetes integration
27. NRI plugin: for pods with a `compute` claim, mount the shim and agent socket, set `LD_PRELOAD`, add pod and claim tags.
28. Claim watcher: read `compute` from each pod's `ResourceClaim`.
29. Pod mapper: match a registered process to its pod, container and GPU.
30. Pick the first DRA driver to support and test against it.
31. Helm chart: agent DaemonSet, NRI plugin, RBAC.
32. End-to-end test on a real one-node cluster with the chatbot and report-job example from the README.
33. Check cases: pod without a claim is untouched, shares over 100, pod deleted while paused.

**Done when:** applying the README's YAML gives 70/30, and deleting the DaemonSet leaves apps running normally. This is the **first release (v0.1)**.

## Stage 6: accounting, limits and priority
34. Per-app GPU-time accounting in the agent. Choose the measuring method first; this is an open question.
35. Share top-up for apps that give up part of their turn (the PyTorch shortfall from week 2).
36. Caps: pause an app when its window is used up, from the `dynagpu.io/compute-limit` annotation.
37. Priority: pause lower apps when a high app wakes; pause once per burst, not per request.
38. Study the L40S cap error (up to +4.3 points, likely clock boost) and document or correct it.
39. Tests: caps of 20, 40 and 80% alone and shared; priority p99 latency with 1, 2 and 8 low apps.

**Done when:** caps hold within 1 point on H100 and the measured L40S gap is documented; priority p99 is about 1 ms.

## Stage 7: visibility
40. Prometheus metrics: GPU time, throttled time, preemptions, wait time, enforcement level.
41. A Grafana dashboard, and a Go `dgctl` to show live turns and shares.
42. Write the enforcement level into the claim status, so users see what they really got.

## Stage 8: multi-GPU
43. Gang scheduling: switch all GPUs of one app together, using agent-driven windows.
44. Test with NCCL on 2 GPUs, then 4 or more, and with NVLink.
45. Until this stage ships, v0.1 refuses or warns on multi-GPU pods instead of giving 35% for a 70% share.

## Stage 9: hardening and upstream
46. Turn the spike tests into a conformance suite that any backend can run.
47. Public support matrix: GPU model by driver version by CUDA version.
48. Soak test for days, and find the cause of the 12 to 190 ms slow-call tail.
49. Docs: install guide, "HAMi-core for memory, DynaGPU for time", and a clear list of what it is not.
50. Propose a standard `compute` capacity to Kubernetes WG Device Management.
51. Public launch post, then a CNCF Sandbox application once an outside user exists.
52. Other vendors (Intel or AMD first) only after each passes its own test week.

## Main risks
- The driver controls are undocumented, so a driver update can break us. Guard: tested-driver list, start-up check, driver matrix in CI.
- A hostile app can raise its own turn. Guard: say clearly it is not a security boundary.
- A pause or resume bug could hang a user's app. Guard: shim-side lease and the 10,000-cycle test.
- NVIDIA could ship weighted turns itself. Guard: vendor-neutral core and upstream `compute` capacity.
- One person and a wide scope. Guard: v0.1 is shares on one GPU only.

## Open decisions
- A separate project, or a compute backend proposed inside HAMi?
- Which DRA driver first? HAMi's DRA driver already publishes `compute`.
- Multi-GPU: your week-3 notes call it a first-release need, but the README roadmap puts it last. This plan refuses multi-GPU pods in v0.1 and adds them in Stage 8. Agree?
- Keep the name DynaGPU or change it now, before the Go module path is fixed?
