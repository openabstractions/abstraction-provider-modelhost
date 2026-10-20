//go:build !windows && !darwin && !linux

package host

import "errors"

func promptFreeBytes(string) (uint64, error) { return 0, errors.ErrUnsupported }
