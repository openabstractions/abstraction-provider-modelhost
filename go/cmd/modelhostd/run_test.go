package main

import (
	"context"
	"io"
)

// run runs one modelhostd command as main does, under a root context.
func run(args []string, stdout, stderr io.Writer, getenv func(string) string) int {
	return runContext(context.Background(), args, stdout, stderr, getenv)
}
