// The link to the node agent: one background thread that registers the app,
// applies what the agent asks for, and undoes it if the agent goes away.
#ifndef DYNAGPU_LINK_H
#define DYNAGPU_LINK_H

#include <pthread.h>

#include "track.h"

// The tracking tables and their lock, shared with the ioctl hook.
extern struct trk g_trk;
extern pthread_mutex_t g_mu;

// Start the link thread if it is not running. Cheap to call again.
void link_start(void);

// The tracked objects changed: make the link thread look again. Safe to
// call with g_mu held.
void link_wake(void);

// After fork, in the child: the thread did not survive, so start clean.
void link_reset_after_fork(void);

#endif
