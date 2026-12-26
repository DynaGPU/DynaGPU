# Security

## What DynaGPU protects, and what it does not

DynaGPU shares GPU **time** between apps that trust each other. **It is not a security boundary.**

- An app can change its own turn length, because the NVIDIA driver lets a process control its own GPU queue. A hostile app can take more GPU time than it was given.
- DynaGPU does not limit GPU memory.
- For tenants that do not trust each other, give each its own GPU or a hardware slice (NVIDIA MIG).

Reports that only show an app taking extra GPU time for itself describe this known limit, not a vulnerability.

## What counts as a vulnerability

- One app pausing, slowing or reading data from **another** app through DynaGPU.
- Gaining privileges on the node or in the cluster through the agent, the NRI plugin or the shim.
- Anything that makes an app hang and not resume when the agent stops.

## How to report

Please do not open a public issue. Use GitHub's private reporting: on the repository page, open **Security**, then **Report a vulnerability**.

You should get a first reply within 7 days. DynaGPU is pre-release, so there are no supported versions yet; fixes go to `main`.
