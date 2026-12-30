package kube

import (
	"context"
	"errors"
	"sort"
	"time"

	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	metav1ac "k8s.io/client-go/applyconfigurations/meta/v1"
	resourcev1ac "k8s.io/client-go/applyconfigurations/resource/v1"
)

// ConditionTimeShare is the condition the agent sets on a claim's devices:
// whether the claim's share of GPU time is in force on the node.
const ConditionTimeShare = "dynagpu.io/TimeShare"

// fieldManager owns the condition, and nothing else, in the claim's status.
const fieldManager = "dynagpu-agent"

// ErrClaimGone means there is no such allocated claim to write to.
var ErrClaimGone = errors.New("the claim is gone or not allocated")

// ClaimRef names a ResourceClaim.
type ClaimRef struct{ Namespace, Name string }

func (c ClaimRef) String() string { return c.Namespace + "/" + c.Name }

// Verdict is what the agent has to say about a claim.
type Verdict struct {
	Status  metav1.ConditionStatus
	Reason  string // one CamelCase word
	Message string
}

// ManagedClaims lists the claims that give a share of GPU time to a
// container on this node, sorted.
func (s *State) ManagedClaims() []ClaimRef {
	s.mu.RLock()
	seen := map[ClaimRef]bool{}
	for _, grants := range s.byPod {
		for _, g := range grants {
			if g.Managed {
				seen[ClaimRef{g.Namespace, g.Claim}] = true
			}
		}
	}
	s.mu.RUnlock()
	out := make([]ClaimRef, 0, len(seen))
	for c := range seen {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].String() < out[j].String() })
	return out
}

// SetClaimCondition writes the verdict as the ConditionTimeShare condition
// of every device in the claim that holds GPU time. Nothing else in the
// claim is touched: the condition is applied under the agent's own field
// manager, next to whatever the device's driver wrote.
func (s *State) SetClaimCondition(ctx context.Context, ref ClaimRef, v Verdict) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	claims := s.client.ResourceV1().ResourceClaims(ref.Namespace)
	// Read it fresh: for the devices, and for when the condition last
	// changed, which a restarted agent does not remember.
	claim, err := claims.Get(ctx, ref.Name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) || (err == nil && claim.Status.Allocation == nil) {
		return ErrClaimGone
	}
	if err != nil {
		return err
	}

	status := resourcev1ac.ResourceClaimStatus()
	for _, r := range claim.Status.Allocation.Devices.Results {
		if _, ok := s.capacity(r.ConsumedCapacity); !ok {
			continue
		}
		since := metav1.Now()
		if old := timeShareCondition(claim, &r); old != nil && old.Status == v.Status {
			since = old.LastTransitionTime
		}
		dev := resourcev1ac.AllocatedDeviceStatus().WithDriver(r.Driver).WithPool(r.Pool).WithDevice(r.Device).
			WithConditions(metav1ac.Condition().WithType(ConditionTimeShare).WithStatus(v.Status).
				WithReason(v.Reason).WithMessage(v.Message).WithLastTransitionTime(since))
		if r.ShareID != nil {
			dev.WithShareID(string(*r.ShareID))
		}
		status.WithDevices(dev)
	}
	if len(status.Devices) == 0 {
		return ErrClaimGone
	}
	_, err = claims.ApplyStatus(ctx, resourcev1ac.ResourceClaim(ref.Name, ref.Namespace).WithStatus(status),
		metav1.ApplyOptions{FieldManager: fieldManager, Force: true})
	if apierrors.IsNotFound(err) {
		return ErrClaimGone
	}
	return err
}

// timeShareCondition finds the condition already on an allocated device.
func timeShareCondition(claim *resourcev1.ResourceClaim, r *resourcev1.DeviceRequestAllocationResult) *metav1.Condition {
	for i := range claim.Status.Devices {
		d := &claim.Status.Devices[i]
		if d.Driver != r.Driver || d.Pool != r.Pool || d.Device != r.Device || !sameShareID(d.ShareID, r.ShareID) {
			continue
		}
		for j := range d.Conditions {
			if d.Conditions[j].Type == ConditionTimeShare {
				return &d.Conditions[j]
			}
		}
	}
	return nil
}

func sameShareID(a *string, b *types.UID) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return *a == string(*b)
}
