# Contributing to DynaGPU

Thanks for your interest. DynaGPU is at an early stage, so issues, test results and questions are as useful as code.

## Before you start

- Read the [README](README.md) for what DynaGPU is and is not, and [the plan](docs/plan.md) for what is being built now.
- For anything larger than a small fix, open an issue first so we can agree on the approach.
- Design decisions live in [`docs/design/`](docs/design/). A change to a decision needs a change to its document.

## Build and test

You need Go 1.22 or newer and `golangci-lint` v2.

```bash
make          # build bin/dynagpu-agent
make test     # unit tests
make lint     # go vet and golangci-lint
make check    # all three, as CI runs them
```

The shim is C and needs NVIDIA's open driver headers at a tested driver version:

```bash
git clone --depth 1 --branch 610.57.04 \
    https://github.com/NVIDIA/open-gpu-kernel-modules.git ~/open-gpu-kernel-modules
make shim         # build shim/build/libdynagpu.so
make shim-test    # its unit and end-to-end tests, against a fake driver: no GPU needed
```

The whole of DynaGPU can also be run in a throwaway [kind](https://kind.sigs.k8s.io) cluster with a fake GPU. It needs docker, kind 0.32 or newer, kubectl and helm, and takes about six minutes:

```bash
make cluster-test
```

The fake driver only proves the shim's own logic. Tests that need a real GPU are in [`spike/`](spike/README.md) and do not run in CI. If your change touches the shim or the driver calls, run them on a GPU machine and say in the pull request which GPU and driver you used.

## Pull requests

- Keep each pull request to one change.
- Add or update tests for what you change.
- CI must pass: build, tests, lint, shim build and sign-off check.
- Changes reach `main` only through pull requests.

## Sign your commits (DCO)

Every commit must carry a `Signed-off-by` line. It states that you wrote the change or have the right to submit it, under the [Developer Certificate of Origin](https://developercertificate.org/).

```bash
git commit -s -m "agent: add turn planner"
```

## Driver code

Use only the headers from NVIDIA's [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) (MIT). Never copy code from NVIDIA's proprietary driver or from projects without a licence. Nothing from the headers is copied into this repository; they are fetched at build time.

## Licence

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
