//go:build !darwin

package conv

import "os"

// recallSyncSegment makes a segment file's contents reach the disk before
// anything written afterwards does, so that no manifest written later can
// outlast a power failure that the segment it lists did not.
func recallSyncSegment(file *os.File) error {
	return file.Sync()
}
