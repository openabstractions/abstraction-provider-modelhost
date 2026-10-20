package host

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"

	cas "github.com/openabstractions/abstraction-cas/go"
)

// PackageNeeds is the need an engine package's launch measured at load
// (resource RES-L9), kept in a provider state folder for the holder
// (holder.Options.Needs). One record per package names the launch it
// measured: the build, each part's model, path and size, and the options.
// Another launch reads no need and replaces the record when it is measured.
// An unreadable record reads no need and is replaced in the same way.
type PackageNeeds struct {
	path, launch string
	report       func(error)
	mu           sync.Mutex
}

type packageNeed struct {
	Launch string `json:"launch"`
	Bytes  int64  `json:"bytes"`
}

// NewPackageNeeds keeps p's measured need under state for this launch of
// parts and options. report receives a record that could not be read or
// written.
func NewPackageNeeds(state string, p *IPCPackage, parts map[string]PartSource, options map[string]string, report func(error)) *PackageNeeds {
	h := sha256.New()
	field := func(s string) { fmt.Fprintf(h, "%d:%s;", len(s), s) }
	field(p.Name())
	field(p.Pin.Release)
	field(p.BuildFolder)
	for _, role := range slices.Sorted(maps.Keys(parts)) {
		part := parts[role]
		field(role)
		field(part.Model)
		field(part.Path)
		size := int64(-1)
		if info, err := os.Stat(part.Path); err == nil {
			size = info.Size()
		}
		field(strconv.FormatInt(size, 10))
	}
	for _, name := range slices.Sorted(maps.Keys(options)) {
		field(name)
		field(options[name])
	}
	return &PackageNeeds{path: filepath.Join(state, "package-needs", p.Name()+".json"),
		launch: hex.EncodeToString(h.Sum(nil)), report: report}
}

// Need is the bytes this launch measured at its last load, or 0.
func (n *PackageNeeds) Need(string) int64 {
	n.mu.Lock()
	defer n.mu.Unlock()
	data, err := cas.ReadLimit(n.path, 4096)
	if err == nil && data == nil {
		return 0
	}
	var record packageNeed
	if err == nil {
		err = json.Unmarshal(data, &record)
	}
	if err != nil {
		n.fail(fmt.Errorf("engine package need %s unreadable, the stated amount is leased: %w", n.path, err))
		return 0
	}
	if record.Launch != n.launch || record.Bytes < 0 {
		return 0
	}
	return record.Bytes
}

// Measured records bytes as this launch's need.
func (n *PackageNeeds) Measured(_ string, bytes int64) {
	n.mu.Lock()
	defer n.mu.Unlock()
	data, err := json.Marshal(packageNeed{Launch: n.launch, Bytes: bytes})
	if err == nil {
		err = os.MkdirAll(filepath.Dir(n.path), 0o700)
	}
	if err == nil {
		err = cas.Change(n.path, func([]byte) ([]byte, error) { return data, nil })
	}
	if err != nil {
		n.fail(fmt.Errorf("engine package need %s not kept: %w", n.path, err))
	}
}

func (n *PackageNeeds) fail(err error) {
	if n.report != nil {
		n.report(err)
	}
}
