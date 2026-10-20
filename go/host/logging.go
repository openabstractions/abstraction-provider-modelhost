package host

import (
	"log/slog"
	"os"

	logging "github.com/openabstractions/abstraction-logging/go"
	"github.com/openabstractions/abstraction-logging/go/service/diagnostics"
)

func resolvedDiagnostics(program string) (slog.Handler, func()) {
	return diagnostics.ResolveDiagnostics(program, os.Stderr, logging.Resolve)
}
