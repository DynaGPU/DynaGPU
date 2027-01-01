// Package kube keeps a node's view of the cluster: which containers on this
// node were given how much GPU time by their resource claims.
//
// The share comes from Dynamic Resource Allocation. A pod's ResourceClaim
// asks for capacity, for example "compute: 70", and the scheduler records
// what it granted in the claim's allocation as consumed capacity. That
// record is what is enforced: not what the pod asked for, and not anything
// the app says about itself.
package kube

import (
	"context"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"sync"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/workqueue"
)

// DefaultCapacityName is the capacity that stands for GPU time, out of 100.
const DefaultCapacityName = "compute"

// Options configures a State.
type Options struct {
	// NodeName is this node. Only its pods are watched.
	NodeName string
	// CapacityName is the DRA capacity that holds the share of GPU time.
	// A driver may qualify it, as in "gpu.example.com/compute"; that matches
	// too. Default DefaultCapacityName.
	CapacityName string
	// OnChange is called, from another goroutine, whenever a grant changed.
	OnChange func()
	Logger   *slog.Logger
}

// Grant is what one container was given.
type Grant struct {
	PodUID    string
	Namespace string
	Pod       string
	Container string

	// Managed is true when the container has a share of GPU time to enforce.
	Managed bool
	// Share of a GPU's time, 1 to 100, when Managed.
	Share int
	// Limit is the most GPU time the container may have, however idle the
	// GPU is, from the pod's LimitAnnotation; 0 is no limit.
	Limit int
	// Priority is 1 when the pod's PriorityAnnotation says "high", else 0.
	Priority int
	// Group is the pod's GroupAnnotation: the job the pod is one part of.
	Group string
	// Claim is the ResourceClaim the share comes from, when Managed.
	Claim string
	// Reason says why not, when not Managed.
	Reason string
}

// State is the node's view. Its lookups answer from memory.
type State struct {
	client kubernetes.Interface
	opts   Options
	log    *slog.Logger

	mu            sync.RWMutex
	byContainerID map[string]Grant
	byPod         map[string]map[string]Grant // pod UID -> container name -> grant
	containerIDs  map[string][]string         // pod UID -> its container IDs
	uidByKey      map[string]string           // "namespace/name" -> pod UID
	claims        map[string]*resourcev1.ResourceClaim
	claimUsers    map[string]map[string]bool // claim key -> pod UIDs

	synced chan struct{}
}

// New returns a State. Nothing is watched until Run.
func New(client kubernetes.Interface, opts Options) (*State, error) {
	if opts.NodeName == "" {
		return nil, fmt.Errorf("the node name is not set")
	}
	if opts.CapacityName == "" {
		opts.CapacityName = DefaultCapacityName
	}
	if opts.Logger == nil {
		opts.Logger = slog.Default()
	}
	return &State{
		client: client, opts: opts, log: opts.Logger,
		byContainerID: map[string]Grant{}, byPod: map[string]map[string]Grant{},
		containerIDs: map[string][]string{}, uidByKey: map[string]string{}, claims: map[string]*resourcev1.ResourceClaim{},
		claimUsers: map[string]map[string]bool{}, synced: make(chan struct{}),
	}, nil
}

// ByContainerID returns the grant of a running container, by the runtime's
// container ID (without the "containerd://" prefix).
func (s *State) ByContainerID(id string) (Grant, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	g, ok := s.byContainerID[id]
	return g, ok
}

// ByPodContainer returns the grant of a container by pod UID and container
// name. Unlike ByContainerID it works before the container has started.
func (s *State) ByPodContainer(podUID, container string) (Grant, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	g, ok := s.byPod[podUID][container]
	return g, ok
}

// OnChange sets the function called, from another goroutine, whenever a
// grant changed. Set it before Run.
func (s *State) OnChange(f func()) { s.opts.OnChange = f }

// Synced is closed once every pod already on the node has been looked at.
func (s *State) Synced() <-chan struct{} { return s.synced }

// Run watches the node's pods until ctx is done.
func (s *State) Run(ctx context.Context) error {
	factory := informers.NewSharedInformerFactoryWithOptions(s.client, 10*time.Minute,
		informers.WithTweakListOptions(func(o *metav1.ListOptions) {
			o.FieldSelector = fields.OneTermEqualSelector("spec.nodeName", s.opts.NodeName).String()
		}))
	informer := factory.Core().V1().Pods().Informer()
	queue := workqueue.NewTypedRateLimitingQueue(workqueue.DefaultTypedControllerRateLimiter[string]())
	defer queue.ShutDown()

	enqueue := func(obj any) {
		if key, err := cache.DeletionHandlingMetaNamespaceKeyFunc(obj); err == nil {
			queue.Add(key)
		}
	}
	if _, err := informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    enqueue,
		UpdateFunc: func(_, obj any) { enqueue(obj) },
		DeleteFunc: enqueue,
	}); err != nil {
		return err
	}

	factory.Start(ctx.Done())
	if !cache.WaitForCacheSync(ctx.Done(), informer.HasSynced) {
		return ctx.Err()
	}
	// Everything listed so far is in the queue. Mark where that ends, so
	// Synced means "all of those were resolved", not just "listed".
	const syncMark = "\x00synced"
	queue.Add(syncMark)

	go func() {
		<-ctx.Done()
		queue.ShutDown()
	}()
	for {
		key, shutdown := queue.Get()
		if shutdown {
			return nil
		}
		if key == syncMark {
			close(s.synced)
			queue.Forget(key)
			queue.Done(key)
			continue
		}
		if err := s.sync(ctx, informer.GetStore(), key); err != nil {
			s.log.Warn("could not work out a pod's GPU shares, trying again", "pod", key, "err", err)
			queue.AddRateLimited(key)
		} else {
			queue.Forget(key)
		}
		queue.Done(key)
	}
}

// sync works out the grants of one pod again.
func (s *State) sync(ctx context.Context, store cache.Store, key string) error {
	obj, exists, err := store.GetByKey(key)
	if err != nil {
		return err
	}
	var pod *corev1.Pod
	if exists {
		pod, _ = obj.(*corev1.Pod)
	}
	if pod == nil || pod.Spec.NodeName != s.opts.NodeName {
		s.forget(key)
		return nil
	}

	grants := map[string]Grant{}
	users := map[string]bool{}
	var firstErr error
	all := append(append([]corev1.Container{}, pod.Spec.InitContainers...), pod.Spec.Containers...)
	for _, c := range all {
		g, claimKeys, err := s.grant(ctx, pod, &c)
		if err != nil && firstErr == nil {
			firstErr = err
		}
		grants[c.Name] = g
		for _, k := range claimKeys {
			users[k] = true
		}
	}

	var ids []string
	statuses := append(append([]corev1.ContainerStatus{}, pod.Status.InitContainerStatuses...), pod.Status.ContainerStatuses...)
	byID := map[string]Grant{}
	for _, st := range statuses {
		// "containerd://<id>"; empty until the container is created.
		if _, id, ok := strings.Cut(st.ContainerID, "://"); ok && id != "" {
			if g, ok := grants[st.Name]; ok {
				ids = append(ids, id)
				byID[id] = g
			}
		}
	}

	uid := string(pod.UID)
	if old, ok := s.uidOf(key); ok && old != uid {
		s.forget(key) // deleted and created again under the same name
	}
	s.mu.Lock()
	s.uidByKey[key] = uid
	newGrants := !sameGrants(s.byPod[uid], grants)
	changed := newGrants || !sameIDs(s.containerIDs[uid], ids)
	for _, id := range s.containerIDs[uid] {
		delete(s.byContainerID, id)
	}
	for id, g := range byID {
		s.byContainerID[id] = g
	}
	s.byPod[uid] = grants
	s.containerIDs[uid] = ids
	s.setClaimUsers(uid, users)
	s.mu.Unlock()

	if newGrants {
		for name, g := range grants {
			if g.Managed {
				s.log.Info("GPU share", "pod", key, "container", name, "share", g.Share, "claim", g.Claim)
			}
		}
	}
	if changed {
		s.changed()
	}
	return firstErr
}

// forget drops a pod that is gone.
func (s *State) forget(key string) {
	s.mu.Lock()
	uid, known := s.uidByKey[key]
	if known {
		for _, id := range s.containerIDs[uid] {
			delete(s.byContainerID, id)
		}
		delete(s.byPod, uid)
		delete(s.containerIDs, uid)
		delete(s.uidByKey, key)
		s.setClaimUsers(uid, nil)
	}
	s.mu.Unlock()
	if known {
		s.changed()
	}
}

func (s *State) uidOf(key string) (string, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	uid, ok := s.uidByKey[key]
	return uid, ok
}

func (s *State) changed() {
	if s.opts.OnChange != nil {
		go s.opts.OnChange()
	}
}

// setClaimUsers records which claims a pod uses, and drops cached claims
// nobody on the node uses any more. Called with s.mu held.
func (s *State) setClaimUsers(podUID string, claimKeys map[string]bool) {
	for key, pods := range s.claimUsers {
		if !claimKeys[key] {
			delete(pods, podUID)
			if len(pods) == 0 {
				delete(s.claimUsers, key)
				delete(s.claims, key)
			}
		}
	}
	for key := range claimKeys {
		if s.claimUsers[key] == nil {
			s.claimUsers[key] = map[string]bool{}
		}
		s.claimUsers[key][podUID] = true
	}
}

// GroupAnnotation is the pod annotation that names the job a pod is one
// part of. The pods of a namespace with the same value are one app: on a
// node where they use several GPUs they can be switched on them together.
const GroupAnnotation = "dynagpu.io/group"

// PriorityAnnotation is the pod annotation that says the pod's GPU work
// should not wait: "high". When such an app says it has work, the other
// apps on its GPUs are paused for it.
const PriorityAnnotation = "dynagpu.io/priority"

// LimitAnnotation is the pod annotation for the most GPU time each of its containers
// with a share may have, out of 100, however idle the GPU is. It must be at
// least the share; a value that is not is ignored, and logged.
const LimitAnnotation = "dynagpu.io/compute-limit"

func (s *State) limit(pod *corev1.Pod, share int) int {
	v, ok := pod.Annotations[LimitAnnotation]
	if !ok {
		return 0
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n < share || n > 100 {
		s.opts.Logger.Warn("ignoring the pod's limit: it must be a whole number from the share to 100",
			"pod", pod.Namespace+"/"+pod.Name, "annotation", LimitAnnotation, "value", v, "share", share)
		return 0
	}
	return n
}

// grant works out what one container was given.
func (s *State) grant(ctx context.Context, pod *corev1.Pod, c *corev1.Container) (Grant, []string, error) {
	g := Grant{PodUID: string(pod.UID), Namespace: pod.Namespace, Pod: pod.Name, Container: c.Name}
	if len(c.Resources.Claims) == 0 {
		g.Reason = "the container uses no resource claim"
		return g, nil, nil
	}

	type found struct {
		share int
		claim string
	}
	var shares []found
	var keys []string
	for _, ref := range c.Resources.Claims {
		name, ok := claimName(pod, ref.Name)
		if !ok {
			// A claim made from a template gets its name when it is created.
			g.Reason = fmt.Sprintf("claim %q has no ResourceClaim yet", ref.Name)
			return g, keys, nil
		}
		key := pod.Namespace + "/" + name
		keys = append(keys, key)
		claim, err := s.claim(ctx, pod.Namespace, name)
		if err != nil {
			g.Reason = fmt.Sprintf("claim %s: %v", name, err)
			return g, keys, err
		}
		if claim == nil || claim.Status.Allocation == nil {
			g.Reason = fmt.Sprintf("claim %s is not allocated yet", name)
			return g, keys, nil
		}
		for _, r := range claim.Status.Allocation.Devices.Results {
			// A container may use one request of a claim; subrequests are
			// named "<request>/<subrequest>".
			if ref.Request != "" && r.Request != ref.Request && !strings.HasPrefix(r.Request, ref.Request+"/") {
				continue
			}
			q, ok := s.capacity(r.ConsumedCapacity)
			if !ok {
				continue
			}
			share, err := shareOf(q)
			if err != nil {
				g.Reason = fmt.Sprintf("claim %s, device %s: %v", name, r.Device, err)
				return g, keys, nil
			}
			shares = append(shares, found{share, name})
		}
	}

	switch {
	case len(shares) == 0:
		g.Reason = fmt.Sprintf("its claims hold no %q capacity", s.opts.CapacityName)
	case !allSame(shares, func(f found) int { return f.share }):
		// Telling the GPUs apart needs the device-to-GPU mapping, which is
		// not built yet. Enforcing the wrong share is worse than none.
		g.Reason = "its GPUs have different shares, which is not supported yet"
	default:
		g.Managed, g.Share, g.Claim = true, shares[0].share, shares[0].claim
		g.Limit = s.limit(pod, g.Share)
		g.Group = strings.TrimSpace(pod.Annotations[GroupAnnotation])
		if v, ok := pod.Annotations[PriorityAnnotation]; ok {
			switch strings.TrimSpace(v) {
			case "high":
				g.Priority = 1
			case "", "normal", "low":
			default:
				s.opts.Logger.Warn(`ignoring the pod's priority: it must be "high", "normal" or "low"`,
					"pod", pod.Namespace+"/"+pod.Name, "annotation", PriorityAnnotation, "value", v)
			}
		}
	}
	return g, keys, nil
}

func allSame[T any](xs []T, f func(T) int) bool {
	for _, x := range xs {
		if f(x) != f(xs[0]) {
			return false
		}
	}
	return true
}

// claimName returns the ResourceClaim behind a pod's claim entry.
func claimName(pod *corev1.Pod, entry string) (string, bool) {
	for _, pc := range pod.Spec.ResourceClaims {
		if pc.Name == entry && pc.ResourceClaimName != nil {
			return *pc.ResourceClaimName, true
		}
	}
	for _, st := range pod.Status.ResourceClaimStatuses {
		if st.Name == entry && st.ResourceClaimName != nil {
			return *st.ResourceClaimName, true
		}
	}
	return "", false
}

// claim returns a ResourceClaim, from memory once it is allocated: the
// allocation does not change while a pod uses the claim. A claim that does
// not exist is nil, not an error.
func (s *State) claim(ctx context.Context, ns, name string) (*resourcev1.ResourceClaim, error) {
	key := ns + "/" + name
	s.mu.RLock()
	cached := s.claims[key]
	s.mu.RUnlock()
	if cached != nil {
		return cached, nil
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	claim, err := s.client.ResourceV1().ResourceClaims(ns).Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if claim.Status.Allocation != nil {
		s.mu.Lock()
		s.claims[key] = claim
		s.mu.Unlock()
	}
	return claim, nil
}

// capacity picks the GPU-time capacity out of a device's consumed capacity.
func (s *State) capacity(consumed map[resourcev1.QualifiedName]resource.Quantity) (resource.Quantity, bool) {
	for name, q := range consumed {
		n := string(name)
		if n == s.opts.CapacityName || strings.HasSuffix(n, "/"+s.opts.CapacityName) {
			return q, true
		}
	}
	return resource.Quantity{}, false
}

// shareOf turns a capacity into a share: a whole number from 1 to 100.
func shareOf(q resource.Quantity) (int, error) {
	v, ok := q.AsInt64()
	if !ok || v < 1 || v > 100 {
		return 0, fmt.Errorf("GPU time %s is not a whole number from 1 to 100", q.String())
	}
	return int(v), nil
}

func sameGrants(a, b map[string]Grant) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	return true
}

func sameIDs(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
