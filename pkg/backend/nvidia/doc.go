// Package nvidia is the NVIDIA backend. It talks to the shim inside each
// app, which applies turn lengths and pauses through the NVIDIA driver.
//
// The driver refuses these controls from outside the app, so the agent
// decides and the shim applies (spike/results/week1.md, E2).
package nvidia
