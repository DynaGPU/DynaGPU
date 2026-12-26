#include "rm.h"

#include <string.h>
#include <sys/ioctl.h>

#include "nvtypes.h"
#include "nvos.h"
#include "nvstatus.h"
#include "nv_escape.h"
#include "class/cl2080_notification.h"
#include "class/cla06c.h"
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrla06c.h"

#define NV_IOCTL_MAGIC 'F'

_Static_assert(TRK_ENGINE_COMPUTE == NV2080_ENGINE_TYPE_GRAPHICS, "compute engine type");
_Static_assert(TRK_MAX_CHANS <= NV2080_CTRL_FIFO_DISABLE_CHANNELS_MAX_ENTRIES,
               "a group's channels must fit in one DISABLE_CHANNELS call");
_Static_assert(RM_OK == NV_OK, "RM_OK");

static rm_ioctl_fn real_ioctl;

void rm_init(rm_ioctl_fn fn) { real_ioctl = fn; }

static uint32_t rm_control(int fd, NvHandle client, NvHandle object, NvU32 cmd, void *params,
                           NvU32 size) {
  if (!real_ioctl) return RM_ERR_IOCTL;
  NVOS54_PARAMETERS p;
  memset(&p, 0, sizeof(p));
  p.hClient = client;
  p.hObject = object;
  p.cmd = cmd;
  p.params = (NvP64)(uintptr_t)params;
  p.paramsSize = size;
  int r = real_ioctl(fd, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_CONTROL, NVOS54_PARAMETERS), &p);
  if (r != 0) return RM_ERR_IOCTL;
  return p.status;
}

uint32_t rm_set_timeslice(const struct trk_group *g, uint64_t us) {
  NVA06C_CTRL_TIMESLICE_PARAMS p;
  memset(&p, 0, sizeof(p));
  p.timesliceUs = us;
  return rm_control(g->fd, g->client, g->handle, NVA06C_CTRL_CMD_SET_TIMESLICE, &p, sizeof(p));
}

uint32_t rm_get_timeslice(const struct trk_group *g, uint64_t *us) {
  NVA06C_CTRL_TIMESLICE_PARAMS p;
  memset(&p, 0, sizeof(p));
  uint32_t st =
      rm_control(g->fd, g->client, g->handle, NVA06C_CTRL_CMD_GET_TIMESLICE, &p, sizeof(p));
  if (st == RM_OK) *us = p.timesliceUs;
  return st;
}

uint32_t rm_set_timeslice_checked(const struct trk_group *g, uint64_t us) {
  uint32_t st = rm_set_timeslice(g, us);
  if (st != RM_OK) return st;
  uint64_t got = 0;
  st = rm_get_timeslice(g, &got);
  if (st != RM_OK) return st;
  return got == us ? RM_OK : RM_ERR_READBACK;
}

uint32_t rm_disable_channels(const struct trk_group *g, const struct trk_subdev *sd,
                             int disable) {
  // GPFIFO_SCHEDULE on the group returns OK but does nothing on GSP-based
  // GPUs (spike/results/week2.md), so pause goes through the subdevice.
  NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS p;
  memset(&p, 0, sizeof(p));
  p.bDisable = disable ? NV_TRUE : NV_FALSE;
  p.bOnlyDisableScheduling = NV_FALSE;  // also preempt now
  for (int c = 0; c < g->nchan && c < NV2080_CTRL_FIFO_DISABLE_CHANNELS_MAX_ENTRIES; c++) {
    p.hClientList[p.numChannels] = g->client;
    p.hChannelList[p.numChannels] = g->chans[c];
    p.numChannels++;
  }
  return rm_control(sd->fd, sd->client, sd->handle, NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS, &p,
                    sizeof(p));
}

uint32_t rm_gpu_uuid(const struct trk_subdev *sd, char *out, size_t size) {
  NV2080_CTRL_GPU_GET_GID_INFO_PARAMS p;
  memset(&p, 0, sizeof(p));
  p.index = 0;
  p.flags = NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_ASCII;
  uint32_t st =
      rm_control(sd->fd, sd->client, sd->handle, NV2080_CTRL_CMD_GPU_GET_GID_INFO, &p, sizeof(p));
  if (st != RM_OK) return st;
  size_t n = p.length < sizeof(p.data) ? p.length : sizeof(p.data);
  if (n >= size) n = size - 1;
  memcpy(out, p.data, n);
  out[n] = 0;  // the driver's length may count its own NUL: the string ends at the first one
  return *out ? RM_OK : RM_ERR_IOCTL;
}
