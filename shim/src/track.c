#include "track.h"

#include <string.h>

void trk_init(struct trk *t) { memset(t, 0, sizeof(*t)); }

int trk_add_subdev(struct trk *t, int fd, uint32_t client, uint32_t device, uint32_t handle) {
  if (t->nsubdev >= TRK_MAX_SUBDEVS) {
    t->dropped++;
    return 0;
  }
  struct trk_subdev *s = &t->subdevs[t->nsubdev++];
  s->fd = fd;
  s->client = client;
  s->device = device;
  s->handle = handle;
  return 1;
}

int trk_add_group(struct trk *t, int fd, uint32_t client, uint32_t device, uint32_t handle,
                  uint32_t engine) {
  if (t->ngroup >= TRK_MAX_GROUPS) {
    t->dropped++;
    return 0;
  }
  struct trk_group *g = &t->groups[t->ngroup++];
  // Slots are reused after frees. Clear everything, or a new group would
  // inherit the channels of a freed one.
  memset(g, 0, sizeof(*g));
  g->fd = fd;
  g->client = client;
  g->device = device;
  g->handle = handle;
  g->engine = engine;
  g->gpu = -1;
  return 1;
}

int trk_add_channel(struct trk *t, uint32_t client, uint32_t group, uint32_t handle) {
  struct trk_group *g = trk_find_group(t, client, group);
  if (!g) return 0;  // a channel outside any group we know: not ours
  if (g->nchan >= TRK_MAX_CHANS) {
    t->dropped++;
    return 0;
  }
  g->chans[g->nchan++] = handle;
  return 1;
}

int trk_free(struct trk *t, uint32_t client, uint32_t handle) {
  int whole_client = (handle == client);
  int n = 0;

  for (int i = 0; i < t->ngroup;) {
    struct trk_group *g = &t->groups[i];
    if (g->client != client) {
      i++;
      continue;
    }
    if (whole_client || g->handle == handle || g->device == handle) {
      n += 1 + g->nchan;
      t->groups[i] = t->groups[--t->ngroup];
      continue;  // look at the group that was moved into this slot
    }
    for (int c = 0; c < g->nchan;) {
      if (g->chans[c] == handle) {
        g->chans[c] = g->chans[--g->nchan];
        n++;
      } else {
        c++;
      }
    }
    i++;
  }

  for (int k = 0; k < t->nsubdev;) {
    struct trk_subdev *s = &t->subdevs[k];
    if (s->client == client && (whole_client || s->handle == handle || s->device == handle)) {
      t->subdevs[k] = t->subdevs[--t->nsubdev];
      n++;
      continue;
    }
    k++;
  }
  return n;
}

struct trk_group *trk_find_group(struct trk *t, uint32_t client, uint32_t handle) {
  for (int i = 0; i < t->ngroup; i++)
    if (t->groups[i].client == client && t->groups[i].handle == handle) return &t->groups[i];
  return 0;
}

struct trk_subdev *trk_find_subdev(struct trk *t, uint32_t client, uint32_t device) {
  // Newest first: CUDA may leave an older subdevice of a short-lived client.
  for (int k = t->nsubdev - 1; k >= 0; k--)
    if (t->subdevs[k].client == client && t->subdevs[k].device == device) return &t->subdevs[k];
  return 0;
}
