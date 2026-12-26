// Tracking of the NVIDIA driver objects an app creates.
//
// Pure bookkeeping: no ioctls, no threads, no driver headers. The caller
// holds the lock. Handles are the driver's 32-bit object handles.
#ifndef DYNAGPU_TRACK_H
#define DYNAGPU_TRACK_H

#include <stdint.h>

#define TRK_MAX_GROUPS 64
#define TRK_MAX_CHANS 64  // the driver's limit for one DISABLE_CHANNELS call
#define TRK_MAX_SUBDEVS 32

// Engine type of the compute channel group (NV2080_ENGINE_TYPE_GRAPHICS).
// Copy-engine groups run on their own runlists and are never touched.
#define TRK_ENGINE_COMPUTE 1u

// A channel group (TSG): the app's queue on one GPU engine.
struct trk_group {
  int fd;
  uint32_t client, device, handle, engine;
  uint32_t chans[TRK_MAX_CHANS];
  int nchan;

  // State owned by the agent link (see link.c).
  int gpu;              // index of the GPU this group is on, -1 = not looked up yet
  uint64_t orig_ts;     // the app's own timeslice in µs, 0 = not known yet
  uint64_t applied_ts;  // timeslice we set, 0 = untouched
  int ts_failed;        // setting the timeslice failed: do not retry
  int paused;           // we disabled its channels
  int paused_nchan;     // how many channels were disabled
};

// A subdevice: the object pause and resume are sent to.
struct trk_subdev {
  int fd;
  uint32_t client, device, handle;
};

struct trk {
  struct trk_group groups[TRK_MAX_GROUPS];
  int ngroup;
  struct trk_subdev subdevs[TRK_MAX_SUBDEVS];
  int nsubdev;
  unsigned dropped;  // objects not tracked because a table was full
};

void trk_init(struct trk *t);

// Each returns 1 if the object is now tracked, 0 if not.
int trk_add_subdev(struct trk *t, int fd, uint32_t client, uint32_t device, uint32_t handle);
int trk_add_group(struct trk *t, int fd, uint32_t client, uint32_t device, uint32_t handle,
                  uint32_t engine);
int trk_add_channel(struct trk *t, uint32_t client, uint32_t group, uint32_t handle);

// The app freed an object. Forgets it and everything under it; freeing the
// client handle itself forgets the whole client. Returns how many tracked
// objects were forgotten.
int trk_free(struct trk *t, uint32_t client, uint32_t handle);

struct trk_group *trk_find_group(struct trk *t, uint32_t client, uint32_t handle);

// The subdevice of the same client and device as the group: with several
// GPUs, CUDA creates one device and subdevice per GPU under one client.
struct trk_subdev *trk_find_subdev(struct trk *t, uint32_t client, uint32_t device);

#endif
