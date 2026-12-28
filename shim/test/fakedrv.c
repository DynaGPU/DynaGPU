// A fake NVIDIA driver for tests, loaded with LD_PRELOAD after the shim.
//
// It answers the RM ioctls that the shim watches and sends, keeps the
// timeslice of every channel group and the disabled flag of every channel,
// and writes that state to a file after each change so a test can read it.
// Like the real driver, it refuses a DISABLE_CHANNELS call that names a
// channel that no longer exists.
//
// Environment:
//   FAKEDRV_STATE          file to write the state to
//   FAKEDRV_BAD_READBACK   GET_TIMESLICE returns a different value than was set

#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "nvtypes.h"
#include "nvos.h"
#include "nvstatus.h"
#include "nv_escape.h"
#include "alloc/alloc_channel.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cla06c.h"
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrla06c.h"

#define MAX_OBJ 2048
#define DRIVER_DEFAULT_TS 1000

struct obj {
  int used;
  uint32_t client, handle, parent, cls;
  uint32_t engine;  // channel groups
  uint32_t dev_id;  // devices
  uint64_t ts;      // channel groups
  int disabled;     // channels
};
static struct obj objs[MAX_OBJ];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned errors;

static struct obj *find(uint32_t client, uint32_t handle) {
  for (int i = 0; i < MAX_OBJ; i++)
    if (objs[i].used && objs[i].client == client && objs[i].handle == handle) return &objs[i];
  return 0;
}

static int is_channel(const struct obj *o) { return (o->cls & 0xff) == 0x6f; }

static void write_state(void) {
  const char *path = getenv("FAKEDRV_STATE");
  if (!path) return;
  char tmp[512];
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  FILE *f = fopen(tmp, "w");
  if (!f) return;
  for (int i = 0; i < MAX_OBJ; i++) {
    struct obj *o = &objs[i];
    if (!o->used) continue;
    if (o->cls == KEPLER_CHANNEL_GROUP_A)
      fprintf(f, "tsg %x/%x engine=%u ts=%llu\n", o->client, o->handle, o->engine,
              (unsigned long long)o->ts);
    else if (is_channel(o))
      fprintf(f, "chan %x/%x tsg=%x disabled=%d\n", o->client, o->handle, o->parent, o->disabled);
  }
  fprintf(f, "errors %u\n", errors);
  fclose(f);
  rename(tmp, path);
}

static NvU32 do_alloc(uint32_t client, uint32_t parent, uint32_t handle, uint32_t cls,
                      void *params) {
  if (find(client, handle)) return NV_ERR_INSERT_DUPLICATE_NAME;
  for (int i = 0; i < MAX_OBJ; i++) {
    struct obj *o = &objs[i];
    if (o->used) continue;
    memset(o, 0, sizeof(*o));
    o->used = 1;
    o->client = client;
    o->handle = handle;
    o->parent = parent;
    o->cls = cls;
    if (cls == KEPLER_CHANNEL_GROUP_A) {
      o->ts = DRIVER_DEFAULT_TS;
      if (params) o->engine = ((NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS *)params)->engineType;
    } else if (cls == NV01_DEVICE_0 && params) {
      o->dev_id = ((NV0080_ALLOC_PARAMETERS *)params)->deviceId;
    }
    return NV_OK;
  }
  return NV_ERR_INSUFFICIENT_RESOURCES;
}

static int under(const struct obj *o, uint32_t handle) {
  for (int depth = 0; o && depth < 8; depth++) {
    if (o->handle == handle) return 1;
    if (o->parent == o->handle) return 0;
    o = find(o->client, o->parent);
  }
  return 0;
}

static NvU32 do_free(uint32_t client, uint32_t handle) {
  int doomed[MAX_OBJ] = {0};
  for (int i = 0; i < MAX_OBJ; i++)
    if (objs[i].used && objs[i].client == client && (handle == client || under(&objs[i], handle)))
      doomed[i] = 1;
  for (int i = 0; i < MAX_OBJ; i++)
    if (doomed[i]) objs[i].used = 0;
  return NV_OK;
}

static NvU32 do_control(NVOS54_PARAMETERS *c) {
  struct obj *o = find(c->hClient, c->hObject);
  void *params = (void *)(uintptr_t)c->params;
  switch (c->cmd) {
    case NVA06C_CTRL_CMD_SET_TIMESLICE:
      if (!o || o->cls != KEPLER_CHANNEL_GROUP_A) return NV_ERR_INVALID_OBJECT_HANDLE;
      o->ts = ((NVA06C_CTRL_TIMESLICE_PARAMS *)params)->timesliceUs;
      return NV_OK;
    case NVA06C_CTRL_CMD_GET_TIMESLICE:
      if (!o || o->cls != KEPLER_CHANNEL_GROUP_A) return NV_ERR_INVALID_OBJECT_HANDLE;
      ((NVA06C_CTRL_TIMESLICE_PARAMS *)params)->timesliceUs =
          o->ts + (getenv("FAKEDRV_BAD_READBACK") ? 1 : 0);
      return NV_OK;
    case NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS: {
      if (!o || o->cls != NV20_SUBDEVICE_0) return NV_ERR_INVALID_OBJECT_HANDLE;
      NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS *p = params;
      if (p->numChannels == 0 || p->numChannels > NV2080_CTRL_FIFO_DISABLE_CHANNELS_MAX_ENTRIES)
        return NV_ERR_INVALID_ARGUMENT;
      for (NvU32 i = 0; i < p->numChannels; i++) {
        struct obj *ch = find(p->hClientList[i], p->hChannelList[i]);
        if (!ch || !is_channel(ch)) return NV_ERR_INVALID_CHANNEL;  // nothing is changed
      }
      for (NvU32 i = 0; i < p->numChannels; i++)
        find(p->hClientList[i], p->hChannelList[i])->disabled = p->bDisable ? 1 : 0;
      return NV_OK;
    }
    case NV2080_CTRL_CMD_GPU_GET_GID_INFO: {
      if (!o || o->cls != NV20_SUBDEVICE_0) return NV_ERR_INVALID_OBJECT_HANDLE;
      struct obj *dev = find(o->client, o->parent);
      NV2080_CTRL_GPU_GET_GID_INFO_PARAMS *p = params;
      int n = snprintf((char *)p->data, sizeof(p->data), "GPU-fake-%u", dev ? dev->dev_id : 99);
      p->length = (NvU32)n + 1;
      return NV_OK;
    }
  }
  return NV_OK;
}

int ioctl(int fd, unsigned long request, ...) {
  va_list ap;
  va_start(ap, request);
  void *arg = va_arg(ap, void *);
  va_end(ap);

  if (_IOC_TYPE(request) != 'F' || !arg) {
    int (*next)(int, unsigned long, ...) = dlsym(RTLD_NEXT, "ioctl");
    return next(fd, request, arg);
  }

  unsigned size = _IOC_SIZE(request);
  pthread_mutex_lock(&mu);
  NvU32 st = NV_OK;
  switch (_IOC_NR(request)) {
    case NV_ESC_RM_ALLOC:
      if (size == sizeof(NVOS64_PARAMETERS)) {
        NVOS64_PARAMETERS *p = arg;
        st = p->status = do_alloc(p->hRoot, p->hObjectParent, p->hObjectNew, p->hClass,
                                  (void *)(uintptr_t)p->pAllocParms);
      } else {
        NVOS21_PARAMETERS *p = arg;
        st = p->status = do_alloc(p->hRoot, p->hObjectParent, p->hObjectNew, p->hClass,
                                  (void *)(uintptr_t)p->pAllocParms);
      }
      break;
    case NV_ESC_RM_FREE: {
      NVOS00_PARAMETERS *p = arg;
      st = p->status = do_free(p->hRoot, p->hObjectOld);
      break;
    }
    case NV_ESC_RM_CONTROL: {
      NVOS54_PARAMETERS *p = arg;
      st = p->status = do_control(p);
      break;
    }
  }
  if (st != NV_OK) errors++;
  write_state();
  pthread_mutex_unlock(&mu);
  return 0;
}
