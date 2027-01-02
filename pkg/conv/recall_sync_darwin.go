//go:build darwin

package conv

import (
	"os"

	"golang.org/x/sys/unix"
)

// recallSyncSegment makes a segment file's contents reach the disk before
// anything written afterwards does, so that no manifest written later can
// outlast a power failure that the segment it lists did not.
//
// That order is all a segment needs: it is derived from the database and
// made again when it is lost. F_BARRIERFSYNC gives the order without waiting
// for the drive to empty its cache, which File.Sync does here at about ten
// times the cost.
func recallSyncSegment(file *os.File) error {
	if _, err := unix.FcntlInt(file.Fd(), unix.F_BARRIERFSYNC, 0); err == nil {
		return nil
	}
	// A drive or a file system without barriers.
	return file.Sync()
}
