//go:build !windows

package main

import (
	"errors"
	"net"
)

// peerPID reads no peer id outside Windows; the stand-in refuses every
// connection on an inherited endpoint there.
func peerPID(net.Conn) (int, error) { return 0, errors.ErrUnsupported }
