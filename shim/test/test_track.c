#include "check.h"
#include "track.h"

// One CUDA-like context: a subdevice, two copy-engine groups and one compute
// group with 8 channels, all under one client and device.
static void add_context(struct trk *t, uint32_t client, uint32_t device) {
  CHECK(trk_add_subdev(t, 3, client, device, device + 1));
  CHECK(trk_add_group(t, 3, client, device, device + 0x10, 9));
  CHECK(trk_add_group(t, 3, client, device, device + 0x20, 10));
  CHECK(trk_add_group(t, 3, client, device, device + 0x30, TRK_ENGINE_COMPUTE));
  for (uint32_t c = 0; c < 8; c++)
    CHECK(trk_add_channel(t, client, device + 0x30, device + 0x100 + c));
}

static void test_add_and_find(void) {
  struct trk t;
  trk_init(&t);
  add_context(&t, 0xc1, 0x1000);
  CHECK(t.ngroup == 3 && t.nsubdev == 1);
  struct trk_group *g = trk_find_group(&t, 0xc1, 0x1030);
  CHECK(g && g->engine == TRK_ENGINE_COMPUTE && g->nchan == 8 && g->gpu == -1);
  CHECK(trk_find_group(&t, 0xc2, 0x1030) == 0);  // same handle, other client
  CHECK(trk_find_subdev(&t, 0xc1, 0x1000) != 0);
  CHECK(trk_find_subdev(&t, 0xc1, 0x2000) == 0);
  // A channel in a group we do not know is not tracked.
  CHECK(trk_add_channel(&t, 0xc1, 0x9999, 0x5) == 0);
}

static void test_free_channel_and_group(void) {
  struct trk t;
  trk_init(&t);
  add_context(&t, 0xc1, 0x1000);
  CHECK(trk_free(&t, 0xc1, 0x1103) == 1);
  struct trk_group *g = trk_find_group(&t, 0xc1, 0x1030);
  CHECK(g && g->nchan == 7);
  for (int c = 0; g && c < g->nchan; c++) CHECK(g->chans[c] != 0x1103);
  CHECK(trk_free(&t, 0xc1, 0x1030) == 8);  // the group and its 7 channels
  CHECK(trk_find_group(&t, 0xc1, 0x1030) == 0);
  CHECK(t.ngroup == 2);
  CHECK(trk_free(&t, 0xc1, 0xdead) == 0);  // unknown objects are fine
  CHECK(trk_free(&t, 0xc2, 0x1010) == 0);  // another client's handle
  CHECK(t.ngroup == 2);
}

// The spike bug: a freed group's slot was reused without clearing it, so the
// new group carried channels of the dead one and pause was refused.
static void test_slot_reuse_is_clean(void) {
  struct trk t;
  trk_init(&t);
  add_context(&t, 0xc1, 0x1000);
  struct trk_group *g = trk_find_group(&t, 0xc1, 0x1030);
  g->paused = 1;
  g->applied_ts = 7000;
  g->gpu = 2;
  CHECK(trk_free(&t, 0xc1, 0x1030) == 9);
  CHECK(trk_add_group(&t, 4, 0xc1, 0x1000, 0x1040, TRK_ENGINE_COMPUTE));
  g = trk_find_group(&t, 0xc1, 0x1040);
  CHECK(g && g->nchan == 0 && g->paused == 0 && g->applied_ts == 0 && g->gpu == -1);
}

static void test_free_device_and_client(void) {
  struct trk t;
  trk_init(&t);
  add_context(&t, 0xc1, 0x1000);
  add_context(&t, 0xc1, 0x2000);  // second GPU, same client
  add_context(&t, 0xc2, 0x1000);  // another client using the same handles
  CHECK(t.ngroup == 9 && t.nsubdev == 3);

  CHECK(trk_free(&t, 0xc1, 0x2000) == 3 + 8 + 1);  // the whole device
  CHECK(t.ngroup == 6 && t.nsubdev == 2);
  CHECK(trk_find_group(&t, 0xc1, 0x2030) == 0);
  CHECK(trk_find_group(&t, 0xc1, 0x1030) != 0);

  CHECK(trk_free(&t, 0xc1, 0xc1) == 3 + 8 + 1);  // the whole client
  CHECK(t.ngroup == 3 && t.nsubdev == 1);
  struct trk_group *g = trk_find_group(&t, 0xc2, 0x1030);
  CHECK(g && g->nchan == 8);  // the other client is untouched
}

static void test_newest_subdevice_wins(void) {
  struct trk t;
  trk_init(&t);
  trk_add_subdev(&t, 3, 0xc1, 0x1000, 0xa);
  trk_add_subdev(&t, 5, 0xc1, 0x1000, 0xb);
  struct trk_subdev *s = trk_find_subdev(&t, 0xc1, 0x1000);
  CHECK(s && s->handle == 0xb && s->fd == 5);
}

static void test_full_tables(void) {
  struct trk t;
  trk_init(&t);
  for (uint32_t i = 0; i < TRK_MAX_GROUPS; i++)
    CHECK(trk_add_group(&t, 3, 0xc1, 0x1000, 0x100 + i, TRK_ENGINE_COMPUTE));
  CHECK(trk_add_group(&t, 3, 0xc1, 0x1000, 0x999, TRK_ENGINE_COMPUTE) == 0);
  CHECK(t.ngroup == TRK_MAX_GROUPS && t.dropped == 1);

  for (uint32_t c = 0; c < TRK_MAX_CHANS; c++) CHECK(trk_add_channel(&t, 0xc1, 0x100, 0x5000 + c));
  CHECK(trk_add_channel(&t, 0xc1, 0x100, 0x6000) == 0);
  CHECK(trk_find_group(&t, 0xc1, 0x100)->nchan == TRK_MAX_CHANS && t.dropped == 2);

  for (uint32_t i = 0; i < TRK_MAX_SUBDEVS; i++) CHECK(trk_add_subdev(&t, 3, 0xc1, 0x1000, 0x700 + i));
  CHECK(trk_add_subdev(&t, 3, 0xc1, 0x1000, 0x800) == 0);
  CHECK(t.dropped == 3);

  // Freeing the client empties everything and makes room again.
  trk_free(&t, 0xc1, 0xc1);
  CHECK(t.ngroup == 0 && t.nsubdev == 0);
  CHECK(trk_add_group(&t, 3, 0xc1, 0x1000, 0x999, TRK_ENGINE_COMPUTE));
}

int main(void) {
  test_add_and_find();
  test_free_channel_and_group();
  test_slot_reuse_is_clean();
  test_free_device_and_client();
  test_newest_subdevice_wins();
  test_full_tables();
  CHECK_DONE("test_track");
}
