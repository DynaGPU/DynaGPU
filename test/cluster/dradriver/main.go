// Command fake-dra-driver is a DRA driver for GPUs that do not exist. It is
// for testing DynaGPU in a cluster without GPUs.
//
// It publishes each fake GPU as one device that many claims may share, with
// a "compute" capacity of 100 that claims take a part of. That is all
// DynaGPU needs from a DRA driver: the scheduler does the rest, and writes
// what it granted into the claim.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"

	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/dynamic-resource-allocation/kubeletplugin"
	"k8s.io/dynamic-resource-allocation/resourceslice"
)

type driver struct{ name string }

// PrepareResourceClaims has nothing to prepare: there is no device. It says
// which devices each claim got, and adds nothing to the container.
func (d *driver) PrepareResourceClaims(_ context.Context, claims []*resourceapi.ResourceClaim) (map[types.UID]kubeletplugin.PrepareResult, error) {
	out := map[types.UID]kubeletplugin.PrepareResult{}
	for _, c := range claims {
		var res kubeletplugin.PrepareResult
		if c.Status.Allocation != nil {
			for _, r := range c.Status.Allocation.Devices.Results {
				if r.Driver != d.name {
					continue
				}
				res.Devices = append(res.Devices, kubeletplugin.Device{
					Requests: []string{r.Request}, PoolName: r.Pool, DeviceName: r.Device, ShareID: r.ShareID,
				})
			}
		}
		out[c.UID] = res
		log.Printf("prepared claim %s/%s: %d device(s)", c.Namespace, c.Name, len(res.Devices))
	}
	return out, nil
}

func (d *driver) UnprepareResourceClaims(_ context.Context, claims []kubeletplugin.NamespacedObject) (map[types.UID]error, error) {
	out := map[types.UID]error{}
	for _, c := range claims {
		out[c.UID] = nil
	}
	return out, nil
}

func (d *driver) HandleError(_ context.Context, err error, msg string) {
	log.Printf("error: %s: %v", msg, err)
}

func (d *driver) WatchHealthStatus(ctx context.Context, _ chan<- kubeletplugin.DeviceHealthReport) error {
	<-ctx.Done()
	return nil
}

func main() {
	name := flag.String("driver", "gpu.fake.dynagpu.io", "DRA driver name")
	node := flag.String("node", os.Getenv("NODE_NAME"), "this node's name")
	gpus := flag.Int("gpus", 1, "how many fake GPUs to publish")
	flag.Parse()
	if *node == "" {
		log.Fatal("the node name is not set (NODE_NAME)")
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	cfg, err := rest.InClusterConfig()
	if err != nil {
		log.Fatal(err)
	}
	client, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		log.Fatal(err)
	}
	if err := os.MkdirAll("/var/lib/kubelet/plugins/"+*name, 0o750); err != nil {
		log.Fatal(err)
	}
	helper, err := kubeletplugin.Start(ctx, &driver{name: *name},
		kubeletplugin.DriverName(*name), kubeletplugin.KubeClient(client), kubeletplugin.NodeName(*node))
	if err != nil {
		log.Fatal(err)
	}
	defer helper.Stop()

	var devices []resourceapi.Device
	share, one, hundred := true, resource.MustParse("1"), resource.MustParse("100")
	gib, memory := resource.MustParse("1Gi"), resource.MustParse("80Gi")
	for i := 0; i < *gpus; i++ {
		devices = append(devices, resourceapi.Device{
			Name: fmt.Sprintf("gpu-%d", i),
			// Many claims may hold this device at once...
			AllowMultipleAllocations: &share,
			// ...each taking a whole number of the 100 parts of its time.
			// A claim that does not say how much gets all of it.
			Capacity: map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
				"compute": {Value: hundred, RequestPolicy: &resourceapi.CapacityRequestPolicy{
					Default:    &hundred,
					ValidRange: &resourceapi.CapacityRequestPolicyRange{Min: &one, Max: &hundred, Step: &one},
				}},
				// GPU memory. DynaGPU does not use it; it is here so that the
				// README's example claims apply as they are.
				"memory": {Value: memory, RequestPolicy: &resourceapi.CapacityRequestPolicy{
					Default:    &memory,
					ValidRange: &resourceapi.CapacityRequestPolicyRange{Min: &gib, Max: &memory, Step: &gib},
				}},
			},
		})
	}
	if err := helper.PublishResources(ctx, resourceslice.DriverResources{
		Pools: map[string]resourceslice.Pool{*node: {Slices: []resourceslice.Slice{{Devices: devices}}}},
	}); err != nil {
		log.Fatal(err)
	}
	log.Printf("driver %s on node %s: published %d fake GPU(s)", *name, *node, *gpus)
	<-ctx.Done()
}
