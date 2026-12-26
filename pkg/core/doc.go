// Package core is DynaGPU's vendor-neutral core: the backend interface, the
// turn planner, limits, priority and the safety lease.
//
// It must never import a vendor backend. Backends register themselves at
// start-up. See docs/design/vendor-backends.md.
package core
