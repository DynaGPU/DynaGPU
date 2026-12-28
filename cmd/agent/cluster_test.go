package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
)

const kubeSource = `"shareSource": "kubernetes", "nodeName": "gpu-node-1", "injectShim": false`

// containerID makes a container ID, 64 hex digits, from one letter.
func containerID(c string) string { return strings.Repeat(c, 64) }

// gpuClaim is an allocated ResourceClaim holding this much GPU time.
func gpuClaim(name, compute string) *resourcev1.ResourceClaim {
	return &resourcev1.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: name},
		Status: resourcev1.ResourceClaimStatus{Allocation: &resourcev1.AllocationResult{
			Devices: resourcev1.DeviceAllocationResult{Results: []resourcev1.DeviceRequestAllocationResult{{
				Request: "gpu", Driver: "gpu.example.com", Pool: "gpu-node-1", Device: "gpu-0",
				ConsumedCapacity: map[resourcev1.QualifiedName]resource.Quantity{"compute": resource.MustParse(compute)},
			}}},
		}},
	}
}

// gpuPod is a pod on the node with one container, running as container ID
// id, that uses the named claim.
func gpuPod(name, claim, id string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: name, UID: types.UID("uid-" + name)},
		Spec: corev1.PodSpec{
			NodeName:       "gpu-node-1",
			ResourceClaims: []corev1.PodResourceClaim{{Name: "gpu", ResourceClaimName: &claim}},
			Containers: []corev1.Container{{Name: "app", Resources: corev1.ResourceRequirements{
				Claims: []corev1.ResourceClaim{{Name: "gpu"}}}}},
		},
		Status: corev1.PodStatus{ContainerStatuses: []corev1.ContainerStatus{{Name: "app", ContainerID: "containerd://" + id}}},
	}
}

// inContainer writes what the kernel would say about the app's process: it
// runs in the container with this ID.
func (a *testAgent) inContainer(app *shimtest.App, id string) {
	a.t.Helper()
	dir := filepath.Join(a.dir, "proc", fmt.Sprint(app.Pid()))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		a.t.Fatal(err)
	}
	cgroup := "0::/kubepods.slice/kubepods-pod1234.slice/cri-containerd-" + id + ".scope\n"
	if err := os.WriteFile(filepath.Join(dir, "cgroup"), []byte(cgroup), 0o644); err != nil {
		a.t.Fatal(err)
	}
}

func (a *testAgent) create(objs ...any) {
	a.t.Helper()
	ctx := context.Background()
	for _, o := range objs {
		var err error
		switch o := o.(type) {
		case *corev1.Pod:
			_, err = a.kube.CoreV1().Pods(o.Namespace).Create(ctx, o, metav1.CreateOptions{})
		case *resourcev1.ResourceClaim:
			_, err = a.kube.ResourceV1().ResourceClaims(o.Namespace).Create(ctx, o, metav1.CreateOptions{})
		}
		if err != nil {
			a.t.Fatal(err)
		}
	}
}

// The README's example with Kubernetes as the source: the shares come from
// the pods' claims, and an app cannot talk its way to a bigger one.
func TestAgentSharesFromClaims(t *testing.T) {
	a := newAgent(t, "610.57.04", kubeSource)
	a.kube = fake.NewClientset()
	a.create(gpuClaim("chatbot-gpu", "70"), gpuClaim("report-gpu", "30"),
		gpuPod("chatbot", "chatbot-gpu", containerID("a")), gpuPod("report", "report-gpu", containerID("b")))
	a.start()

	chatbot := shimtest.Start(t, a.sock)
	// The report job lies: it says it is the chatbot's pod with its claim.
	report := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chatbot-gpu", "DYNAGPU_POD_UID=uid-chatbot", "DYNAGPU_CONTAINER=app")
	// A process started by hand on the node, in no container.
	onNode := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chatbot-gpu")
	a.inContainer(chatbot, containerID("a"))
	a.inContainer(report, containerID("b"))

	chatbot.Do("ctx 0")
	report.Do("ctx 0")
	onNode.Do("ctx 0")
	chatbot.Eventually("70% by its claim: 11,667 µs", turn(chatbot, 11667))
	report.Eventually("30% by its claim, whatever it says: 5,000 µs", turn(report, 5000))
	a.logged("app has no GPU share, leaving it alone")
	if got := onNode.Driver().TS[shimtest.ComputeGroup(0)]; got != shimtest.AppTS {
		t.Errorf("the process outside any container has turn %d, want its own %d", got, shimtest.AppTS)
	}

	// The report pod is deleted while its process still runs for a moment:
	// it loses its share, and the chatbot has the GPU's managed time alone.
	if err := a.kube.CoreV1().Pods("default").Delete(context.Background(), "report", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	chatbot.Eventually("alone: the whole 10 ms cycle", turn(chatbot, 10000))
	report.Eventually("no share any more: its own turn back", turn(report, shimtest.AppTS))

	// SIGHUP has nothing to reload here, and must not disturb anything.
	a.reload <- struct{}{}
	a.logged("nothing to reload")
	for _, app := range []*shimtest.App{chatbot, report, onNode} {
		if e := app.Driver().Errors; e != 0 {
			t.Errorf("the driver refused %d calls", e)
		}
	}
}

// The app is on the GPU before the cluster says anything about its pod: it
// is left alone until then, and gets its share when the pod appears.
func TestAgentPodKnownLater(t *testing.T) {
	a := newAgent(t, "610.57.04", kubeSource)
	a.kube = fake.NewClientset()
	a.start()

	app := shimtest.Start(t, a.sock)
	other := shimtest.Start(t, a.sock)
	a.inContainer(app, containerID("a"))
	a.inContainer(other, containerID("b"))
	app.Do("ctx 0")
	other.Do("ctx 0")
	a.logged("its container is not known yet")
	if got := app.Driver().TS[shimtest.ComputeGroup(0)]; got != shimtest.AppTS {
		t.Fatalf("turn %d before the pod is known, want its own %d", got, shimtest.AppTS)
	}

	a.create(gpuClaim("a-gpu", "90"), gpuClaim("b-gpu", "10"),
		gpuPod("a", "a-gpu", containerID("a")), gpuPod("b", "b-gpu", containerID("b")))
	app.Eventually("90%: 45 ms", turn(app, 45000))
	other.Eventually("10%: 5 ms", turn(other, 5000))
}

func TestAgentKubernetesNeedsNodeName(t *testing.T) {
	t.Setenv("NODE_NAME", "")
	a := newAgent(t, "610.57.04", `"shareSource": "kubernetes", "injectShim": false`)
	a.kube = fake.NewClientset()
	a.start()
	select {
	case err := <-a.done:
		if err == nil || !strings.Contains(err.Error(), "node name") {
			t.Errorf("run returned %v, want an error about the node name", err)
		}
		a.cancel = nil
	case <-timeAfter():
		t.Fatal("the agent started without a node name")
	}
}
