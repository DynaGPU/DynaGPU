package nriplugin

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
)

// InstallShim copies the shim library from the agent's own files to the
// directory on the node that containers get mounted.
//
// The copy is put in place with a rename, so a container never sees half a
// file, and apps that already run keep the copy they loaded.
func InstallShim(src, hostDir string) error {
	want, err := os.ReadFile(src)
	if err != nil {
		return fmt.Errorf("shim library: %w", err)
	}
	if len(want) == 0 {
		return fmt.Errorf("shim library %s is empty", src)
	}
	dst := filepath.Join(hostDir, ShimFile)
	if have, err := os.ReadFile(dst); err == nil && bytes.Equal(have, want) {
		return nil
	}
	// Apps of any user must be able to read it.
	if err := os.MkdirAll(hostDir, 0o755); err != nil {
		return err
	}
	if err := os.Chmod(hostDir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(hostDir, ".shim-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name()) //nolint:errcheck // gone already after the rename
	if _, err := tmp.Write(want); err != nil {
		tmp.Close() //nolint:errcheck // the write error is the one to report
		return err
	}
	if err := tmp.Chmod(0o755); err != nil {
		tmp.Close() //nolint:errcheck // as above
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), dst)
}
