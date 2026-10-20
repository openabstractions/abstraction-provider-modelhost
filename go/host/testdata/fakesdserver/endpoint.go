package main

import (
	"fmt"
	"net"
	"os"
	"strconv"
	"strings"
)

// endpointPrefix is OA's sd-server's --listen-ip form, oa-endpoint:<N>.
const endpointPrefix = "oa-endpoint:"

// adopt takes the listener the launcher handed over as oa-endpoint:<N> and
// keeps only connections whose kernel peer id is the launcher's, read at
// start, as OA's sd-server does (adopters/sdcpp oa_endpoint.h). Each refused
// peer's process id is appended to refusals when it is named.
func adopt(argument, refusals string) (net.Listener, error) {
	n, err := strconv.ParseUint(strings.TrimPrefix(argument, endpointPrefix), 10, 64)
	if err != nil {
		return nil, fmt.Errorf("the endpoint %q: %v", argument, err)
	}
	file := os.NewFile(uintptr(n), "inherited-endpoint")
	listener, err := net.FileListener(file)
	file.Close()
	if err != nil {
		return nil, err
	}
	if _, ok := listener.(*net.UnixListener); !ok {
		listener.Close()
		return nil, fmt.Errorf("the inherited endpoint is no AF_UNIX listener")
	}
	return &admitting{Listener: listener, launcher: os.Getppid(), refusals: refusals}, nil
}

type admitting struct {
	net.Listener
	launcher int
	refusals string
}

func (a *admitting) Accept() (net.Conn, error) {
	for {
		c, err := a.Listener.Accept()
		if err != nil {
			return nil, err
		}
		peer, err := peerPID(c)
		if err == nil && peer == a.launcher {
			return c, nil
		}
		fmt.Fprintf(os.Stderr, "fakesdserver: refused a connection from process %d (%v)\n", peer, err)
		if a.refusals != "" {
			if f, ferr := os.OpenFile(a.refusals, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); ferr == nil {
				fmt.Fprintf(f, "%d\n", peer)
				f.Close()
			}
		}
		c.Close()
	}
}
