// The NVIDIA driver calls DynaGPU makes, sent on the app's own file
// descriptor and RM client. The driver refuses them from any other process
// (spike/results/week1.md, E2), which is why they live inside the app.
#ifndef DYNAGPU_RM_H
#define DYNAGPU_RM_H

#include <stddef.h>
#include <stdint.h>

#include "track.h"

typedef int (*rm_ioctl_fn)(int, unsigned long, ...);

// Statuses are the driver's NV_STATUS codes (0 = NV_OK), plus these:
#define RM_OK 0u
#define RM_ERR_IOCTL 0xffffffffu     // the ioctl call itself failed
#define RM_ERR_READBACK 0xfffffff0u  // the driver did not keep the value we set

// The real ioctl to use. Must be called before anything else.
void rm_init(rm_ioctl_fn real_ioctl);

uint32_t rm_set_timeslice(const struct trk_group *g, uint64_t us);
uint32_t rm_get_timeslice(const struct trk_group *g, uint64_t *us);

// Set the timeslice, then read it back. RM_ERR_READBACK if they differ:
// on such a driver DynaGPU must not claim to enforce anything.
uint32_t rm_set_timeslice_checked(const struct trk_group *g, uint64_t us);

// Pause (disable=1) or resume (disable=0) every channel of a group. Pausing
// also preempts the group off the GPU before returning.
uint32_t rm_disable_channels(const struct trk_group *g, const struct trk_subdev *sd, int disable);

// The GPU's UUID as text ("GPU-..."), the same one nvidia-smi shows.
uint32_t rm_gpu_uuid(const struct trk_subdev *sd, char *out, size_t size);

#endif
