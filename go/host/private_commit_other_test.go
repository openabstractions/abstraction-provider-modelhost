//go:build !windows

package host

import "errors"

func processPrivateCommit(int) (uint64, error) {
	return 0, errors.New("private commit is read on Windows only")
}
