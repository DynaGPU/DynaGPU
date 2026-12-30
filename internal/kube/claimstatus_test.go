package kube

import (
	"context"
	"errors"
	"testing"

	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
)

func allocated(name string, results ...resourcev1.DeviceRequestAllocationResult) *resourcev1.ResourceClaim {
	return &resourcev1.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: name},
		Status: resourcev1.ResourceClaimStatus{Allocation: &resourcev1.AllocationResult{
			Devices: resourcev1.DeviceAllocationResult{Results: results}}},
	}
}

func device(name string, capacity string) resourcev1.DeviceRequestAllocationResult {
	return resourcev1.DeviceRequestAllocationResult{Request: "gpu", Driver: "gpu.example.com", Pool: "node", Device: name,
		ConsumedCapacity: map[resourcev1.QualifiedName]resource.Quantity{resourcev1.QualifiedName(capacity): resource.MustParse("70")}}
}

// The condition lands on the devices that hold GPU time, next to what the
// driver wrote, and keeps its time while its status stays the same.
func TestSetClaimCondition(t *testing.T) {
	ctx := context.Background()
	client := fake.NewClientset()
	claim := allocated("c", device("gpu-0", "compute"), device("nic-0", "bandwidth"))
	// The driver has already said something about the GPU.
	claim.Status.Devices = []resourcev1.AllocatedDeviceStatus{{Driver: "gpu.example.com", Pool: "node", Device: "gpu-0",
		Conditions: []metav1.Condition{{Type: "Ready", Status: metav1.ConditionTrue, Reason: "Up",
			LastTransitionTime: metav1.Now()}}}}
	if _, err := client.ResourceV1().ResourceClaims("default").Create(ctx, claim, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	s, err := New(client, Options{NodeName: "node"})
	if err != nil {
		t.Fatal(err)
	}
	ref := ClaimRef{"default", "c"}
	read := func() map[string]metav1.Condition {
		t.Helper()
		got, err := client.ResourceV1().ResourceClaims("default").Get(ctx, "c", metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		out := map[string]metav1.Condition{}
		for _, d := range got.Status.Devices {
			for _, c := range d.Conditions {
				out[d.Device+" "+c.Type] = c
			}
		}
		if got.Status.Allocation == nil || len(got.Status.Allocation.Devices.Results) != 2 {
			t.Fatalf("the allocation was touched: %+v", got.Status.Allocation)
		}
		return out
	}

	if err := s.SetClaimCondition(ctx, ref, Verdict{metav1.ConditionTrue, "Enforced", "70%"}); err != nil {
		t.Fatal(err)
	}
	got := read()
	first := got["gpu-0 "+ConditionTimeShare]
	if first.Status != metav1.ConditionTrue || first.Reason != "Enforced" || first.Message != "70%" || first.LastTransitionTime.IsZero() {
		t.Errorf("condition: %+v", first)
	}
	if got["gpu-0 Ready"].Reason != "Up" {
		t.Errorf("the driver's own condition was lost: %+v", got)
	}
	if len(got) != 2 {
		t.Errorf("want only the GPU's two conditions, got %+v", got)
	}

	// Same status, new words: the time of the last change stays.
	if err := s.SetClaimCondition(ctx, ref, Verdict{metav1.ConditionTrue, "Enforced", "71%"}); err != nil {
		t.Fatal(err)
	}
	if c := read()["gpu-0 "+ConditionTimeShare]; c.Message != "71%" || !c.LastTransitionTime.Equal(&first.LastTransitionTime) {
		t.Errorf("after a new message: %+v, first %+v", c, first)
	}
	if err := s.SetClaimCondition(ctx, ref, Verdict{metav1.ConditionFalse, "NotEnforced", "no"}); err != nil {
		t.Fatal(err)
	}
	if c := read()["gpu-0 "+ConditionTimeShare]; c.Status != metav1.ConditionFalse || read()["gpu-0 Ready"].Reason != "Up" {
		t.Errorf("after turning false: %+v", c)
	}
}

func TestSetClaimConditionNothingToWriteTo(t *testing.T) {
	ctx := context.Background()
	client := fake.NewClientset()
	for _, c := range []*resourcev1.ResourceClaim{
		{ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: "pending"}},
		allocated("no-gpu-time", device("nic-0", "bandwidth")),
	} {
		if _, err := client.ResourceV1().ResourceClaims("default").Create(ctx, c, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	s, _ := New(client, Options{NodeName: "node"})
	for _, name := range []string{"missing", "pending", "no-gpu-time"} {
		if err := s.SetClaimCondition(ctx, ClaimRef{"default", name}, Verdict{metav1.ConditionTrue, "Enforced", ""}); !errors.Is(err, ErrClaimGone) {
			t.Errorf("%s: got %v, want ErrClaimGone", name, err)
		}
	}
}
