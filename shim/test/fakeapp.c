// A fake GPU app for tests. It makes the driver calls a CUDA app makes when
// it creates and frees contexts, on commands read from stdin:
//
//   urgent <ms>      call dynagpu_urgent(<ms>), as an app with urgent work would
//   ctx <gpu>        create a context on GPU <gpu>, then set CUDA's 2048 µs timeslice
//   ctx-nots <gpu>   the same, without setting a timeslice
//   free <n>         free context n's whole client (as cudaDeviceReset does)
//   freegroup <n>    free only context n's compute channel group
//   freechan <n>     free one channel of context n's compute group
//   fork <gpu>       fork a child that creates a context and stays for 2 s
//   quit
//
// It answers each command with one line: "ok ..." or "err ...".
// Context n uses client handle 0xc1d00000+n; inside it the handles are fixed:
// device 0x1000, subdevice 0x1001, copy groups 0x1010 and 0x1020, compute
// group 0x1030, compute channels 0x1100..0x1107.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // RTLD_DEFAULT
#endif
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "nvtypes.h"
#include "nvos.h"
#include "nvstatus.h"
#include "nv_escape.h"
#include "alloc/alloc_channel.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cla06c.h"
#include "ctrl/ctrla06c.h"

static int fd;
static int nctx;

static NvU32 rm_alloc(NvHandle client, NvHandle parent, NvHandle handle, NvU32 cls, void *params) {
  NVOS21_PARAMETERS p;
  memset(&p, 0, sizeof(p));
  p.hRoot = client;
  p.hObjectParent = parent;
  p.hObjectNew = handle;
  p.hClass = cls;
  p.pAllocParms = (NvP64)(uintptr_t)params;
  if (ioctl(fd, _IOWR('F', NV_ESC_RM_ALLOC, NVOS21_PARAMETERS), &p) != 0) return 0xffffffff;
  return p.status;
}

// CUDA uses the newer, larger allocation struct for some objects.
static NvU32 rm_alloc64(NvHandle client, NvHandle parent, NvHandle handle, NvU32 cls,
                        void *params) {
  NVOS64_PARAMETERS p;
  memset(&p, 0, sizeof(p));
  p.hRoot = client;
  p.hObjectParent = parent;
  p.hObjectNew = handle;
  p.hClass = cls;
  p.pAllocParms = (NvP64)(uintptr_t)params;
  if (ioctl(fd, _IOWR('F', NV_ESC_RM_ALLOC, NVOS64_PARAMETERS), &p) != 0) return 0xffffffff;
  return p.status;
}

static NvU32 rm_free(NvHandle client, NvHandle parent, NvHandle handle) {
  NVOS00_PARAMETERS p;
  memset(&p, 0, sizeof(p));
  p.hRoot = client;
  p.hObjectParent = parent;
  p.hObjectOld = handle;
  if (ioctl(fd, _IOWR('F', NV_ESC_RM_FREE, NVOS00_PARAMETERS), &p) != 0) return 0xffffffff;
  return p.status;
}

static NvU32 group(NvHandle client, NvHandle handle, NvU32 engine, int nchan, NvHandle chan0) {
  NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS gp;
  memset(&gp, 0, sizeof(gp));
  gp.engineType = engine;
  NvU32 st = rm_alloc64(client, 0x1000, handle, KEPLER_CHANNEL_GROUP_A, &gp);
  for (int c = 0; c < nchan && st == NV_OK; c++)
    st = rm_alloc(client, handle, chan0 + (NvU32)c, 0xc56f, 0);
  return st;
}

static NvU32 make_ctx(NvU32 gpu, int set_ts) {
  NvHandle client = 0xc1d00000u + (NvU32)nctx++;
  NvU32 st = rm_alloc(client, client, client, 0x41, 0);
  NV0080_ALLOC_PARAMETERS dp;
  memset(&dp, 0, sizeof(dp));
  dp.deviceId = gpu;
  if (st == NV_OK) st = rm_alloc(client, client, 0x1000, NV01_DEVICE_0, &dp);
  if (st == NV_OK) st = rm_alloc(client, 0x1000, 0x1001, NV20_SUBDEVICE_0, 0);
  if (st == NV_OK) st = group(client, 0x1010, 9, 1, 0x1200);
  if (st == NV_OK) st = group(client, 0x1020, 10, 1, 0x1201);
  if (st == NV_OK) st = group(client, 0x1030, 1, 8, 0x1100);
  if (st == NV_OK && set_ts) {
    NVA06C_CTRL_TIMESLICE_PARAMS tp;
    memset(&tp, 0, sizeof(tp));
    tp.timesliceUs = 2048;
    NVOS54_PARAMETERS c;
    memset(&c, 0, sizeof(c));
    c.hClient = client;
    c.hObject = 0x1030;
    c.cmd = NVA06C_CTRL_CMD_SET_TIMESLICE;
    c.params = (NvP64)(uintptr_t)&tp;
    c.paramsSize = sizeof(tp);
    if (ioctl(fd, _IOWR('F', NV_ESC_RM_CONTROL, NVOS54_PARAMETERS), &c) != 0) return 0xffffffff;
    st = c.status;
  }
  return st;
}

static void answer(NvU32 st, const char *what, int n) {
  if (st == NV_OK)
    printf("ok %s %d\n", what, n);
  else
    printf("err %s %d status=0x%x\n", what, n, st);
  fflush(stdout);
}

int main(void) {
  fd = open("/dev/null", O_RDWR);
  char line[128];
  while (fgets(line, sizeof(line), stdin)) {
    char cmd[32] = "";
    unsigned n = 0;
    sscanf(line, "%31s %u", cmd, &n);
    if (!strcmp(cmd, "ctx")) {
      NvU32 st = make_ctx(n, 1);
      answer(st, "ctx", nctx - 1);
    } else if (!strcmp(cmd, "ctx-nots")) {
      NvU32 st = make_ctx(n, 0);
      answer(st, "ctx", nctx - 1);
    } else if (!strcmp(cmd, "free")) {
      NvHandle client = 0xc1d00000u + n;
      answer(rm_free(client, client, client), "free", (int)n);
    } else if (!strcmp(cmd, "freegroup")) {
      answer(rm_free(0xc1d00000u + n, 0x1000, 0x1030), "freegroup", (int)n);
    } else if (!strcmp(cmd, "freechan")) {
      answer(rm_free(0xc1d00000u + n, 0x1030, 0x1107), "freechan", (int)n);
    } else if (!strcmp(cmd, "fork")) {
      pid_t pid = fork();
      if (pid == 0) {
        nctx = 100;  // the child's handles must not collide with the parent's
        NvU32 st = make_ctx(n, 1);
        sleep(2);
        _exit(st == NV_OK ? 0 : 1);
      }
      answer(pid > 0 ? NV_OK : 1, "fork", (int)pid);
    } else if (!strcmp(cmd, "urgent")) {
      // What a real app does: look the function up, and carry on without it.
      int (*urgent)(unsigned) = (int (*)(unsigned))dlsym(RTLD_DEFAULT, "dynagpu_urgent");
      answer(urgent && urgent(n) == 0 ? NV_OK : 1, "urgent", (int)n);
    } else if (!strcmp(cmd, "quit")) {
      break;
    } else {
      printf("err unknown 0\n");
      fflush(stdout);
    }
  }
  while (wait(0) > 0) {
  }
  return 0;
}
