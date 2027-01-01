//go:build !darwin && !linux

package server

import (
	"errors"
	"time"
)

var errNoNativeProcessInfo = errors.New("no native process inspection on this platform")

func nativeProcessStart(int) (time.Time, error) { return time.Time{}, errNoNativeProcessInfo }

func nativeProcessArgs(int) ([]string, error) { return nil, errNoNativeProcessInfo }
