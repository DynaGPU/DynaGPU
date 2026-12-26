# Shim

The production shim will live here: a small C library loaded into each GPU app with `LD_PRELOAD`.

It is not written yet. Until Stage 2 of [the plan](../docs/plan.md), the working shim is the spike version in [`spike/shim/dynagpu_shim.c`](../spike/shim/dynagpu_shim.c), and CI builds that one.
