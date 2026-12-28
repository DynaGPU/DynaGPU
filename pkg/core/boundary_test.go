package core

import (
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"
)

// The core must stay vendor-neutral: it may not import any backend.
func TestCoreImportsNoBackend(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, e := range entries {
		// Tests may use the fake backend; the package itself may not.
		if !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		f, err := parser.ParseFile(token.NewFileSet(), e.Name(), nil, parser.ImportsOnly)
		if err != nil {
			t.Fatal(err)
		}
		checked++
		for _, imp := range f.Imports {
			if strings.Contains(imp.Path.Value, "/pkg/backend") || strings.Contains(imp.Path.Value, "shimproto") {
				t.Errorf("%s imports %s: the core must not depend on a vendor backend", e.Name(), imp.Path.Value)
			}
		}
	}
	if checked == 0 {
		t.Fatal("no Go files checked")
	}
}
