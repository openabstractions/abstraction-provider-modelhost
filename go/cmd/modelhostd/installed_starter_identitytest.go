//go:build oa_identitytest

package main

import "os"

// A test build names the runtime that started it as the account's installed
// runtime when OA_TEST_STARTER_IS_INSTALLED is 1, so a test runtime stands
// where the person's runtime does.
func init() {
	if os.Getenv("OA_TEST_STARTER_IS_INSTALLED") != "1" {
		return
	}
	installedLeaseEndpoint = func() (string, error) { return os.Getenv("ABSTRACTION_RESOURCE_ENDPOINT"), nil }
}
