package rerank

import (
	"errors"
	"strings"
	"testing"
	"time"
)

// replaceSupervisorRegistration puts a registration in the state given, for
// the length of the test, and returns the process's own. With done
// open, the registration is still in progress.
func replaceSupervisorRegistration(t *testing.T, registration supervisorExecutableRegistration, done chan struct{}, err error) supervisorExecutableRegistration {
	t.Helper()
	// TestMain started the registration of the test executable; wait for it
	// before replacing it.
	actual, actualErr := registeredSupervisorExecutableResult()
	if actualErr != nil {
		t.Fatalf("register the test executable: %v", actualErr)
	}
	registeredSupervisorExecutable.Lock()
	actualDone := registeredSupervisorExecutable.done
	registeredSupervisorExecutable.supervisorExecutableRegistration = registration
	registeredSupervisorExecutable.done, registeredSupervisorExecutable.err = done, err
	registeredSupervisorExecutable.Unlock()
	t.Cleanup(func() {
		registeredSupervisorExecutable.Lock()
		registeredSupervisorExecutable.supervisorExecutableRegistration = actual
		registeredSupervisorExecutable.done, registeredSupervisorExecutable.err = actualDone, nil
		registeredSupervisorExecutable.Unlock()
	})
	return actual
}

func TestSupervisorRegistrationFailureStopsOnlyTheRerankerLaunch(t *testing.T) {
	done := make(chan struct{})
	close(done)
	replaceSupervisorRegistration(t, supervisorExecutableRegistration{}, done, errors.New("executable vanished"))

	// A command that never starts the reranker is dispatched as usual.
	if handled, err := RunSupervisorCommand([]string{"conv", "recall"}); handled || err != nil {
		t.Fatalf("RunSupervisorCommand = %t, %v; want an ordinary command left to its dispatch", handled, err)
	}
	// Launching the reranker reports why its supervisor cannot be staged.
	if _, err := (&RerankerManager{}).findSupervisorExecutable(); err == nil || !strings.Contains(err.Error(), "executable vanished") {
		t.Fatalf("findSupervisorExecutable error = %v, want the registration failure", err)
	}
}

func TestRerankerLaunchWaitsForTheSupervisorRegistration(t *testing.T) {
	done := make(chan struct{})
	actual := replaceSupervisorRegistration(t, supervisorExecutableRegistration{}, done, nil)

	type result struct {
		registration supervisorExecutableRegistration
		err          error
	}
	found := make(chan result, 1)
	go func() {
		registration, err := (&RerankerManager{}).findSupervisorExecutable()
		found <- result{registration, err}
	}()
	select {
	case got := <-found:
		t.Fatalf("findSupervisorExecutable returned %+v, %v before the registration finished", got.registration, got.err)
	case <-time.After(50 * time.Millisecond):
	}

	registeredSupervisorExecutable.Lock()
	registeredSupervisorExecutable.supervisorExecutableRegistration = actual
	registeredSupervisorExecutable.Unlock()
	close(done)
	got := <-found
	if got.err != nil || got.registration.Path != actual.Path || got.registration.Digest != actual.Digest {
		t.Fatalf("findSupervisorExecutable = %+v, %v; want the finished registration of %q", got.registration, got.err, actual.Path)
	}
}
