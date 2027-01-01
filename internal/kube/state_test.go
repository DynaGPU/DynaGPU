package kube

import (
	"context"
	"io"
	"log/slog"
	"sync/atomic"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
)

const (
	node = "gpu-node-1"
	wait = 5 * time.Second
)

// ---- builders ----

type result struct {
	request  string
	device   string
	capacity map[string]string
}

// claim builds an allocated ResourceClaim. With no results it is not
// allocated yet.
func claim(name string, results ...result) *resourcev1.ResourceClaim {
	c := &resourcev1.ResourceClaim{ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: name}}
	if len(results) == 0 {
		return c
	}
	c.Status.Allocation = &resourcev1.AllocationResult{}
	for _, r := range results {
		res := resourcev1.DeviceRequestAllocationResult{Request: r.request, Driver: "gpu.example.com",
			Pool: node, Device: r.device, ConsumedCapacity: map[resourcev1.QualifiedName]resource.Quantity{}}
		for k, v := range r.capacity {
			res.ConsumedCapacity[resourcev1.QualifiedName(k)] = resource.MustParse(v)
		}
		c.Status.Allocation.Devices.Results = append(c.Status.Allocation.Devices.Results, res)
	}
	return c
}

func gpu(compute string) result {
	return result{request: "gpu", device: "gpu-0", capacity: map[string]string{"compute": compute, "memory": "50Gi"}}
}

type ctr struct {
	name   string
	claims []corev1.ResourceClaim // entries in resources.claims
	id     string                 // container ID once created, "" before
}

// pod builds a pod on the test node whose claim entry "gpu" is the named
// ResourceClaim.
func pod(name, claimName string, ctrs ...ctr) *corev1.Pod {
	p := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: name, UID: types.UID("uid-" + name)},
		Spec:       corev1.PodSpec{NodeName: node},
	}
	if claimName != "" {
		p.Spec.ResourceClaims = []corev1.PodResourceClaim{{Name: "gpu", ResourceClaimName: &claimName}}
	}
	for _, c := range ctrs {
		p.Spec.Containers = append(p.Spec.Containers, corev1.Container{
			Name: c.name, Resources: corev1.ResourceRequirements{Claims: c.claims}})
		st := corev1.ContainerStatus{Name: c.name}
		if c.id != "" {
			st.ContainerID = "containerd://" + c.id
		}
		p.Status.ContainerStatuses = append(p.Status.ContainerStatuses, st)
	}
	return p
}

var usesGPU = []corev1.ResourceClaim{{Name: "gpu"}}

// ---- harness ----

type harness struct {
	t       *testing.T
	client  *fake.Clientset
	s       *State
	changes atomic.Int64
}

func start(t *testing.T, opts Options, objs ...any) *harness {
	t.Helper()
	h := &harness{t: t, client: fake.NewClientset()}
	ctx, cancel := context.WithCancel(context.Background())
	for _, o := range objs {
		switch o := o.(type) {
		case *corev1.Pod:
			if _, err := h.client.CoreV1().Pods(o.Namespace).Create(ctx, o, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
		case *resourcev1.ResourceClaim:
			if _, err := h.client.ResourceV1().ResourceClaims(o.Namespace).Create(ctx, o, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
		}
	}
	opts.NodeName = node
	opts.Logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	opts.OnChange = func() { h.changes.Add(1) }
	s, err := New(h.client, opts)
	if err != nil {
		t.Fatal(err)
	}
	h.s = s
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	t.Cleanup(func() {
		cancel()
		select {
		case err := <-done:
			if err != nil {
				t.Errorf("Run returned %v", err)
			}
		case <-time.After(wait):
			t.Error("Run did not return")
		}
	})
	select {
	case <-s.Synced():
	case <-time.After(wait):
		t.Fatal("never synced")
	}
	return h
}

func (h *harness) eventually(what string, cond func() bool) {
	h.t.Helper()
	for deadline := time.Now().Add(wait); !cond(); time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			h.t.Fatalf("never happened: %s", what)
		}
	}
}

func (h *harness) update(p *corev1.Pod) {
	h.t.Helper()
	if _, err := h.client.CoreV1().Pods(p.Namespace).Update(context.Background(), p, metav1.UpdateOptions{}); err != nil {
		h.t.Fatal(err)
	}
}

// managed waits for a container ID to have this share.
func (h *harness) managed(id string, share int) Grant {
	h.t.Helper()
	var g Grant
	h.eventually("container "+id+" is managed", func() bool {
		var ok bool
		g, ok = h.s.ByContainerID(id)
		return ok && g.Managed && g.Share == share
	})
	return g
}

// ---- tests ----

func TestGrantFromClaim(t *testing.T) {
	h := start(t, Options{},
		claim("chatbot-gpu", gpu("70")),
		pod("chatbot", "chatbot-gpu", ctr{name: "server", claims: usesGPU, id: "aaa"}, ctr{name: "sidecar", id: "bbb"}))

	g := h.managed("aaa", 70)
	want := Grant{PodUID: "uid-chatbot", Namespace: "default", Pod: "chatbot", Container: "server",
		Managed: true, Share: 70, Claim: "chatbot-gpu"}
	if g != want {
		t.Errorf("grant %+v, want %+v", g, want)
	}
	// The same answer by pod and container name, for before the container exists.
	if g2, ok := h.s.ByPodContainer("uid-chatbot", "server"); !ok || g2 != want {
		t.Errorf("ByPodContainer: %+v, %v", g2, ok)
	}
	// A container of the pod that does not use the claim is not managed.
	if g, ok := h.s.ByContainerID("bbb"); !ok || g.Managed || g.Reason == "" {
		t.Errorf("sidecar: %+v, %v", g, ok)
	}
	if _, ok := h.s.ByContainerID("zzz"); ok {
		t.Error("an unknown container ID was found")
	}
	h.eventually("OnChange is called", func() bool { return h.changes.Load() > 0 })
	if got := h.s.ManagedClaims(); len(got) != 1 || got[0] != (ClaimRef{"default", "chatbot-gpu"}) {
		t.Errorf("ManagedClaims: %v", got)
	}
}

func TestNotManaged(t *testing.T) {
	tests := map[string]struct {
		claim *resourcev1.ResourceClaim
		ctr   ctr
	}{
		"claim without compute capacity": {
			claim("c", result{request: "gpu", device: "gpu-0", capacity: map[string]string{"memory": "50Gi"}}),
			ctr{name: "app", claims: usesGPU, id: "aaa"}},
		"claim not allocated yet":  {claim("c"), ctr{name: "app", claims: usesGPU, id: "aaa"}},
		"claim does not exist":     {nil, ctr{name: "app", claims: usesGPU, id: "aaa"}},
		"share of 0":               {claim("c", gpu("0")), ctr{name: "app", claims: usesGPU, id: "aaa"}},
		"share over 100":           {claim("c", gpu("150")), ctr{name: "app", claims: usesGPU, id: "aaa"}},
		"share not a whole number": {claim("c", gpu("70500m")), ctr{name: "app", claims: usesGPU, id: "aaa"}},
		"another request of the claim": {
			claim("c", result{request: "other", device: "gpu-0", capacity: map[string]string{"compute": "70"}}),
			ctr{name: "app", claims: []corev1.ResourceClaim{{Name: "gpu", Request: "gpu"}}, id: "aaa"}},
		"two GPUs with different shares": {
			claim("c", gpu("70"), result{request: "gpu2", device: "gpu-1", capacity: map[string]string{"compute": "30"}}),
			ctr{name: "app", claims: usesGPU, id: "aaa"}},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			objs := []any{pod("p", "c", tc.ctr)}
			if tc.claim != nil {
				objs = append(objs, tc.claim)
			}
			h := start(t, Options{}, objs...)
			g, ok := h.s.ByContainerID("aaa")
			if !ok || g.Managed || g.Share != 0 || g.Reason == "" {
				t.Errorf("grant %+v, %v; want known, not managed, with a reason", g, ok)
			}
		})
	}
}

func TestRequestsAndNames(t *testing.T) {
	t.Run("only its own request counts", func(t *testing.T) {
		h := start(t, Options{},
			claim("c", result{request: "big", device: "gpu-0", capacity: map[string]string{"compute": "70"}},
				result{request: "small", device: "gpu-1", capacity: map[string]string{"compute": "30"}}),
			pod("p", "c",
				ctr{name: "a", claims: []corev1.ResourceClaim{{Name: "gpu", Request: "big"}}, id: "aaa"},
				ctr{name: "b", claims: []corev1.ResourceClaim{{Name: "gpu", Request: "small"}}, id: "bbb"}))
		h.managed("aaa", 70)
		h.managed("bbb", 30)
	})
	t.Run("subrequest", func(t *testing.T) {
		h := start(t, Options{},
			claim("c", result{request: "gpu/h100", device: "gpu-0", capacity: map[string]string{"compute": "40"}}),
			pod("p", "c", ctr{name: "a", claims: []corev1.ResourceClaim{{Name: "gpu", Request: "gpu"}}, id: "aaa"}))
		h.managed("aaa", 40)
	})
	t.Run("two GPUs with the same share", func(t *testing.T) {
		h := start(t, Options{},
			claim("c", gpu("50"), result{request: "gpu2", device: "gpu-1", capacity: map[string]string{"compute": "50"}}),
			pod("p", "c", ctr{name: "a", claims: usesGPU, id: "aaa"}))
		h.managed("aaa", 50)
	})
	t.Run("a driver-qualified capacity name", func(t *testing.T) {
		h := start(t, Options{},
			claim("c", result{request: "gpu", device: "gpu-0", capacity: map[string]string{"gpu.example.com/compute": "25"}}),
			pod("p", "c", ctr{name: "a", claims: usesGPU, id: "aaa"}))
		h.managed("aaa", 25)
	})
	t.Run("another capacity name", func(t *testing.T) {
		h := start(t, Options{CapacityName: "cores"},
			claim("c", result{request: "gpu", device: "gpu-0", capacity: map[string]string{"cores": "60", "compute": "10"}}),
			pod("p", "c", ctr{name: "a", claims: usesGPU, id: "aaa"}))
		h.managed("aaa", 60)
	})
	t.Run("a claim made from a template", func(t *testing.T) {
		p := pod("p", "", ctr{name: "a", claims: usesGPU, id: "aaa"})
		tmpl := "chatbot-gpu"
		p.Spec.ResourceClaims = []corev1.PodResourceClaim{{Name: "gpu", ResourceClaimTemplateName: &tmpl}}
		generated := "p-gpu-x7k2f"
		p.Status.ResourceClaimStatuses = []corev1.PodResourceClaimStatus{{Name: "gpu", ResourceClaimName: &generated}}
		h := start(t, Options{}, claim(generated, gpu("70")), p)
		if g := h.managed("aaa", 70); g.Claim != generated {
			t.Errorf("claim %q, want the generated name", g.Claim)
		}
	})
	t.Run("an init container", func(t *testing.T) {
		p := pod("p", "c")
		p.Spec.InitContainers = []corev1.Container{{Name: "warmup", Resources: corev1.ResourceRequirements{Claims: usesGPU}}}
		p.Status.InitContainerStatuses = []corev1.ContainerStatus{{Name: "warmup", ContainerID: "containerd://iii"}}
		h := start(t, Options{}, claim("c", gpu("70")), p)
		h.managed("iii", 70)
	})
}

// A pod's life: created before its container, restarted, deleted.
func TestPodLifecycle(t *testing.T) {
	h := start(t, Options{}, claim("c", gpu("70")))
	ctx := context.Background()

	// The pod exists but its container has not been created: no ID yet.
	p := pod("chatbot", "c", ctr{name: "server", claims: usesGPU})
	if _, err := h.client.CoreV1().Pods("default").Create(ctx, p, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	h.eventually("known by pod and container name", func() bool {
		g, ok := h.s.ByPodContainer("uid-chatbot", "server")
		return ok && g.Managed && g.Share == 70
	})

	p.Status.ContainerStatuses[0].ContainerID = "containerd://first"
	h.update(p)
	h.managed("first", 70)

	// The container restarts: a new ID, and the old one is forgotten.
	before := h.changes.Load()
	p.Status.ContainerStatuses[0].ContainerID = "containerd://second"
	h.update(p)
	h.managed("second", 70)
	if _, ok := h.s.ByContainerID("first"); ok {
		t.Error("the old container ID is still known")
	}
	h.eventually("OnChange after the restart", func() bool { return h.changes.Load() > before })

	// An update that changes nothing we care about is not a change.
	before = h.changes.Load()
	p.Labels = map[string]string{"x": "y"}
	h.update(p)
	time.Sleep(50 * time.Millisecond)
	if h.changes.Load() != before {
		t.Error("OnChange was called for an update that changed no grant")
	}

	if err := h.client.CoreV1().Pods("default").Delete(ctx, "chatbot", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	h.eventually("forgotten after the delete", func() bool {
		_, byID := h.s.ByContainerID("second")
		_, byPod := h.s.ByPodContainer("uid-chatbot", "server")
		return !byID && !byPod
	})
	h.s.mu.RLock()
	leftover := len(h.s.claims) + len(h.s.claimUsers) + len(h.s.uidByKey) + len(h.s.containerIDs)
	h.s.mu.RUnlock()
	if leftover != 0 {
		t.Errorf("%d entries left in memory after the only pod was deleted", leftover)
	}
}

// The claim is allocated after the pod was first seen.
func TestClaimAllocatedLater(t *testing.T) {
	h := start(t, Options{}, claim("c"), pod("p", "c", ctr{name: "app", claims: usesGPU, id: "aaa"}))
	if g, _ := h.s.ByContainerID("aaa"); g.Managed {
		t.Fatalf("managed before the claim is allocated: %+v", g)
	}
	if _, err := h.client.ResourceV1().ResourceClaims("default").UpdateStatus(context.Background(),
		claim("c", gpu("30")), metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	// The pod's next update picks the allocation up.
	p := pod("p", "c", ctr{name: "app", claims: usesGPU, id: "aaa"})
	p.Status.Phase = corev1.PodRunning
	h.update(p)
	h.managed("aaa", 30)
}

func TestOtherNodesAreIgnored(t *testing.T) {
	other := pod("elsewhere", "c", ctr{name: "app", claims: usesGPU, id: "aaa"})
	other.Spec.NodeName = "another-node"
	h := start(t, Options{}, claim("c", gpu("70")), other)
	if _, ok := h.s.ByContainerID("aaa"); ok {
		t.Error("a pod on another node was taken in")
	}
}

func TestNewNeedsNodeName(t *testing.T) {
	if _, err := New(fake.NewClientset(), Options{}); err == nil {
		t.Error("New without a node name was accepted")
	}
}

func TestLimitFromAnnotation(t *testing.T) {
	for _, tc := range []struct {
		value string
		want  int
	}{{"80", 80}, {"70", 70}, {" 100 ", 100}, {"60", 0}, {"101", 0}, {"half", 0}, {"", 0}} {
		p := pod("chatbot", "chatbot-gpu", ctr{name: "server", claims: usesGPU, id: "aaa"})
		p.Annotations = map[string]string{LimitAnnotation: tc.value}
		h := start(t, Options{}, claim("chatbot-gpu", gpu("70")), p)
		if g := h.managed("aaa", 70); g.Limit != tc.want {
			t.Errorf("annotation %q with a share of 70: limit %d, want %d", tc.value, g.Limit, tc.want)
		}
	}
	// No annotation, no limit.
	h := start(t, Options{}, claim("chatbot-gpu", gpu("70")), pod("chatbot", "chatbot-gpu", ctr{name: "server", claims: usesGPU, id: "aaa"}))
	if g := h.managed("aaa", 70); g.Limit != 0 {
		t.Errorf("limit %d without the annotation", g.Limit)
	}
}

func TestPriorityFromAnnotation(t *testing.T) {
	for value, want := range map[string]int{"high": 1, " high ": 1, "normal": 0, "": 0, "urgent": 0} {
		p := pod("chatbot", "chatbot-gpu", ctr{name: "server", claims: usesGPU, id: "aaa"})
		p.Annotations = map[string]string{PriorityAnnotation: value}
		h := start(t, Options{}, claim("chatbot-gpu", gpu("70")), p)
		if g := h.managed("aaa", 70); g.Priority != want {
			t.Errorf("annotation %q: priority %d, want %d", value, g.Priority, want)
		}
	}
}

func TestGroupFromAnnotation(t *testing.T) {
	p := pod("rank-0", "chatbot-gpu", ctr{name: "server", claims: usesGPU, id: "aaa"})
	p.Annotations = map[string]string{GroupAnnotation: " train-42 "}
	h := start(t, Options{}, claim("chatbot-gpu", gpu("70")), p)
	if g := h.managed("aaa", 70); g.Group != "train-42" {
		t.Errorf("group %q", g.Group)
	}
}
