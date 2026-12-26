// Copyright 2026 Seth Bromberger. All Rights Reserved.

// This code was derived from / inspired by Gosl:
// Copyright 2016 The Gosl Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !windows

// Package mpi provides a Go wrapper around the Message Passing Interface (MPI)
// for distributed parallel computation. It supports point-to-point messaging,
// collective operations (broadcast, reduce, allreduce), and communicator
// management.
//
// MPI counts elements with a C int, so a single call can carry at most
// math.MaxInt32 of them. Reduce and Allreduce return an error for longer
// slices; the other calls, which return no error, panic.
package mpi

/*
#include <stdint.h>
#include "mpi.h"

// The functions below finish with every Go pointer they are given before they
// return, and never call back into Go, so their arguments need not escape to
// the heap. Do NOT add nonblocking calls (MPI_Isend, MPI_Irecv, ...) here: MPI
// keeps those buffers after the call returns, and the compiler cannot check it.
// Keep both directives: as of Go 1.27, noescape has no effect on its own.
#cgo noescape MPI_Send
#cgo nocallback MPI_Send
#cgo noescape MPI_Recv
#cgo nocallback MPI_Recv
#cgo noescape MPI_Mrecv
#cgo nocallback MPI_Mrecv
#cgo noescape MPI_Mprobe
#cgo nocallback MPI_Mprobe
#cgo noescape MPI_Probe
#cgo nocallback MPI_Probe
#cgo noescape MPI_Iprobe
#cgo nocallback MPI_Iprobe
#cgo noescape MPI_Get_count
#cgo nocallback MPI_Get_count
#cgo noescape MPI_Comm_rank
#cgo nocallback MPI_Comm_rank
#cgo noescape MPI_Comm_size
#cgo nocallback MPI_Comm_size
#cgo noescape MPI_Bcast
#cgo nocallback MPI_Bcast
#cgo noescape MPI_Reduce
#cgo nocallback MPI_Reduce
#cgo noescape MPI_Allreduce
#cgo nocallback MPI_Allreduce

MPI_Comm     World     = MPI_COMM_WORLD;
MPI_Comm     CommNull  = MPI_COMM_NULL;
MPI_Status*  StIgnore  = MPI_STATUS_IGNORE;

#define DOUBLE_COMPLEX double complex

// MPI_Comm_get_attr yields a pointer to an int for predefined attributes, but
// the stored value itself for user-defined ones. Only the former may be
// dereferenced.
static int getAttr(MPI_Comm comm, int key, intptr_t *val, int *found) {
	void *p = NULL;
	int rc = MPI_Comm_get_attr(comm, key, &p, found);
	if (rc != MPI_SUCCESS || !*found) {
		return rc;
	}
	switch (key) {
	case MPI_TAG_UB:
	case MPI_HOST:
	case MPI_IO:
	case MPI_WTIME_IS_GLOBAL:
	case MPI_UNIVERSE_SIZE:
	case MPI_LASTUSEDCODE:
	case MPI_APPNUM:
		*val = *(int *)p;
		break;
	default:
		*val = (intptr_t)p;
	}
	return rc;
}
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"unsafe"
)

// maxCount is the most elements one MPI call can take: its counts are C ints.
const maxCount = math.MaxInt32

// cCount converts a slice length to an MPI count. It panics if n is over
// maxCount, because a plain conversion would silently pass the wrong length.
func cCount(n int) C.int {
	if n > maxCount {
		panicCount(n)
	}
	return C.int(n)
}

// panicCount is separate to keep cCount cheap enough to inline.
func panicCount(n int) {
	panic(fmt.Sprintf("mpi: %d elements is over the limit of %d per call", n, maxCount))
}

// AnySource and AnyTag are wildcard values for use in receive operations.
const (
	AnySource = C.MPI_ANY_SOURCE
	AnyTag    = C.MPI_ANY_TAG
)

// CommTypeShared is the MPI communicator type for processes sharing memory.
const (
	CommTypeShared = C.MPI_COMM_TYPE_SHARED
)

// Status describes a message that was received or probed: its source, tag, and
// element count.
type Status struct {
	mpiStatus C.MPI_Status
}

// MatchedMessage is an atomically claimed message handle returned by Mprobe.
// It carries the probe status and must be consumed by RecvPrealloc or Recv.
type MatchedMessage struct {
	msg    C.MPI_Message
	status Status
}

// Source returns the rank of the process that sent this message.
func (m *MatchedMessage) Source() int { return m.status.Source() }

// Tag returns the tag of this message.
func (m *MatchedMessage) Tag() int { return m.status.Tag() }

// Error always returns 0 (MPI_SUCCESS).
//
// Deprecated: see Status.Error.
func (m *MatchedMessage) Error() int { return m.status.Error() }

// Count returns the number of elements of type T in this message, or -1 if the
// message is not a whole number of them.
func (m *MatchedMessage) Count[T goTypes]() int { return m.status.Count[T]() }

// RecvPrealloc receives the claimed message into the pre-allocated slice buf.
// This is a pointer receiver because MPI_Mrecv modifies the message handle.
func (m *MatchedMessage) RecvPrealloc[T goTypes](buf []T) Status {
	var s Status
	C.MPI_Mrecv(unsafe.Pointer(unsafe.SliceData(buf)), cCount(len(buf)), dataTypeOf[T](), &m.msg, &s.mpiStatus)
	return s
}

// Recv allocates and returns a slice containing the claimed message. It panics
// if the message is not a whole number of T, leaving it to be received as
// another type.
// This is a pointer receiver because MPI_Mrecv modifies the message handle.
func (m *MatchedMessage) Recv[T goTypes]() ([]T, Status) {
	buf := makeBuf[T](m.status)
	return buf, m.RecvPrealloc(buf)
}

// Mprobe blocks until a message matching source and tag is available, claims
// it atomically, and returns a *MatchedMessage. This is the thread-safe
// alternative to Probe.
func (o *Communicator) Mprobe(source int, tag int) *MatchedMessage {
	m := &MatchedMessage{}
	C.MPI_Mprobe(C.int(source), C.int(tag), o.comm, &m.msg, &m.status.mpiStatus)
	return m
}

// Mrecv atomically claims and receives a message from fromID with the given tag.
// It is equivalent to calling Mprobe followed by Recv on the returned MatchedMessage.
func (o *Communicator) Mrecv[T goTypes](fromID int, tag int) ([]T, Status) {
	return o.Mprobe(fromID, tag).Recv[T]()
}

// Attr retrieves a communicator attribute by key. It returns the attribute
// value, a boolean indicating whether the attribute was set, and any error.
// For user-defined attributes, the value is the stored pointer-sized word.
func (o *Communicator) Attr(attribute int) (int, bool, error) {
	var n C.intptr_t
	var found C.int

	x := C.getAttr(o.comm, C.int(attribute), &n, &found)
	if x != C.MPI_SUCCESS {
		return int(n), int(found) == 1, fmt.Errorf("GetAttr returned error %d", x)
	}
	return int(n), int(found) == 1, nil
}

// MaxTag returns the maximum tag value supported by this communicator. MPI sets
// one limit for all communicators and attaches it only to the world
// communicator, so the lookup always goes there.
func (o *Communicator) MaxTag() (int, error) {
	world := Communicator{comm: C.World}
	x, found, err := world.Attr(C.MPI_TAG_UB)
	if err != nil {
		return -1, err
	}
	if !found {
		return -1, fmt.Errorf("no max tag value found")
	}
	return x, nil
}

// Probe blocks until a message matching source and tag is available, and
// returns its status. The message is not consumed; use a Recv to read it.
func (o *Communicator) Probe(source int, tag int) Status {
	var s Status
	C.MPI_Probe(C.int(source), C.int(tag), o.comm, &s.mpiStatus)
	return s
}

// Count returns the number of elements of type T in the message described by
// this Status, or -1 if the message is not a whole number of them.
func (s Status) Count[T goTypes]() int {
	var n C.int
	C.MPI_Get_count(&s.mpiStatus, dataTypeOf[T](), &n)
	if n == C.MPI_UNDEFINED {
		return -1
	}
	return int(n)
}

// makeBuf allocates a slice to hold the message described by s. It panics if
// the message is not a whole number of T.
func makeBuf[T goTypes](s Status) []T {
	n := s.Count[T]()
	if n < 0 {
		panic(fmt.Sprintf("mpi: message from rank %d with tag %d is not a whole number of %T", s.Source(), s.Tag(), *new(T)))
	}
	return make([]T, n)
}

// Error always returns 0 (MPI_SUCCESS).
//
// Deprecated: there is no error to report. MPI aborts the job if a receive or
// probe fails, so a Status always describes a success, and MPI does not set the
// status's error field for those calls.
func (s Status) Error() int {
	return C.MPI_SUCCESS
}

// Source returns the rank of the processor that sent the message described
// by this Status.
func (s Status) Source() int {
	return int(s.mpiStatus.MPI_SOURCE)
}

// Tag returns the tag of the message described by this Status.
func (s Status) Tag() int {
	return int(s.mpiStatus.MPI_TAG)
}

// IsInitialized reports whether MPI has been initialised and not yet finalised.
func IsInitialized() bool {
	var init, fin C.int
	C.MPI_Initialized(&init)
	C.MPI_Finalized(&fin)
	return init != 0 && fin == 0
}

// MPI is a token representing an active MPI session. It is obtained by calling
// Start or StartThreaded and must be used to access world-level operations and
// create communicators. Only one MPI session may exist per process.
type MPI struct{}

// canStart returns an error if MPI is running or has been finalised.
func canStart() error {
	if IsInitialized() {
		return errors.New("MPI is already initialized")
	}
	var fin C.int
	C.MPI_Finalized(&fin)
	if fin != 0 {
		return errors.New("MPI has been finalized and cannot be started again in this process")
	}
	return nil
}

// Start initialises MPI and returns a session token. It returns an error if
// MPI is already initialised, or was finalised earlier: MPI can be started only
// once per process. MPI's default error handler (MPI_ERRORS_ARE_FATAL) will
// abort the process on any subsequent MPI failure.
//
// Any goroutine may call MPI, but only one at a time; use StartThreaded for
// concurrent calls. Start asks MPI for MPI_THREAD_SERIALIZED, because Go can move
// even a single goroutine between threads. It still succeeds if MPI offers less;
// in that case, call runtime.LockOSThread before Start and make every MPI call
// from that goroutine.
func Start() (*MPI, error) {
	if err := canStart(); err != nil {
		return nil, err
	}
	var got C.int
	C.MPI_Init_thread(nil, nil, C.MPI_THREAD_SERIALIZED, &got)
	return &MPI{}, nil
}

// StartThreaded initialises MPI with full thread support (MPI_THREAD_MULTIPLE)
// and returns a session token. It returns an error if MPI is already
// initialised, was finalised earlier, or does not offer that level. In the last
// case MPI is finalised, so the process can exit cleanly but cannot fall back
// to Start.
func StartThreaded() (*MPI, error) {
	if err := canStart(); err != nil {
		return nil, err
	}
	var x C.int
	C.MPI_Init_thread(nil, nil, C.MPI_THREAD_MULTIPLE, &x)
	if x != C.MPI_THREAD_MULTIPLE {
		C.MPI_Finalize()
		return nil, fmt.Errorf("MPI thread support %d unavailable (got %d)", C.MPI_THREAD_MULTIPLE, x)
	}
	return &MPI{}, nil
}

// Stop finalises MPI. No MPI calls may be made after Stop returns.
func (m *MPI) Stop() {
	C.MPI_Finalize()
}

// WorldRank returns the rank of this process within the world communicator.
func (m *MPI) WorldRank() int {
	var r int32
	C.MPI_Comm_rank(C.World, (*C.int)(unsafe.Pointer(&r)))
	return int(r)
}

// WorldSize returns the number of processes in the world communicator.
func (m *MPI) WorldSize() int {
	var s int32
	C.MPI_Comm_size(C.World, (*C.int)(unsafe.Pointer(&s)))
	return int(s)
}

// WorldTime returns the elapsed wall-clock time in seconds, as reported by
// MPI_Wtime. Useful for portable high-resolution timing.
func (m *MPI) WorldTime() float64 {
	return float64(C.MPI_Wtime())
}

// Communicator wraps an MPI communicator. Use NewCommunicator to obtain one.
type Communicator struct {
	comm C.MPI_Comm
}

// NewCommunicator creates a communicator containing the processes identified
// by ranks. If ranks is nil or empty, the world communicator is returned.
//
// Every process must call it with the same ranks, including those not listed.
// They get a communicator they are not a member of: IsMember returns false, and
// only IsMember and Free may be called on it. MPI can hold a limited number of
// communicators, so call Free on those no longer needed.
func (m *MPI) NewCommunicator(ranks []int) *Communicator {
	var o Communicator
	if len(ranks) == 0 {
		o.comm = C.World
		return &o
	}
	rs := make([]int32, len(ranks))
	for i := range ranks {
		rs[i] = int32(ranks[i])
	}
	n := C.int(len(ranks))
	r := (*C.int)(unsafe.Pointer(unsafe.SliceData(rs)))
	var wgroup, group C.MPI_Group
	C.MPI_Comm_group(C.World, &wgroup)
	C.MPI_Group_incl(wgroup, n, r, &group)
	C.MPI_Comm_create(C.World, group, &o.comm)
	C.MPI_Group_free(&group)
	C.MPI_Group_free(&wgroup)
	return &o
}

// IsMember reports whether this process belongs to the communicator. It returns
// false after Free, except for the world communicator.
func (o *Communicator) IsMember() bool {
	return o.comm != C.CommNull
}

// Free releases the communicator, which must not be used afterward. Every member
// must call it, before MPI is stopped. It does nothing for the world
// communicator, for processes that are not members, or if called again.
func (o *Communicator) Free() {
	if o.comm == C.World || !o.IsMember() {
		return
	}
	C.MPI_Comm_free(&o.comm) // sets o.comm to MPI_COMM_NULL
}

// SplitType splits the communicator using MPI_Comm_split_type.
// func (o *Communicator) SplitType(type int)

// Rank returns the rank of this process within the communicator.
func (o *Communicator) Rank() int {
	var r int32
	C.MPI_Comm_rank(o.comm, (*C.int)(unsafe.Pointer(&r)))
	return int(r)
}

// Size returns the number of processes in the communicator.
func (o *Communicator) Size() int {
	var s int32
	C.MPI_Comm_size(o.comm, (*C.int)(unsafe.Pointer(&s)))
	return int(s)
}

// Abort terminates all processes in the communicator with the given error code.
func (o *Communicator) Abort(errcode int) {
	C.MPI_Abort(o.comm, C.int(errcode))
}

// Barrier blocks until all processes in the communicator have called Barrier.
func (o *Communicator) Barrier() {
	C.MPI_Barrier(o.comm)
}

// Bcast broadcasts x from the root process to all other processes in the
// communicator. All processes must call Bcast with the same root and a
// slice of the same length.
func (o *Communicator) Bcast[T goTypes](x []T, root int) {
	C.MPI_Bcast(unsafe.Pointer(unsafe.SliceData(x)), cCount(len(x)), dataTypeOf[T](), C.int(root), o.comm)
}

// Reduce applies op to orig across all processes and writes the result
// into dest on the root process. orig must have the same length on every
// process. dest is used only on root, where it must have the same length as
// orig and be a different slice; other processes may pass nil.
//
// Returns an error if op is not valid for the data type, if root's dest has
// the wrong length, or if orig has more than math.MaxInt32 elements. A process that returns an error takes no part in the
// reduction, which can leave the others waiting for it.
func (o *Communicator) Reduce[T goTypes](dest, orig []T, op Op, root int) error {
	c_datatype, valid_for_op := getDataTypeAndValidate[T](op)
	if !valid_for_op {
		return fmt.Errorf("DataType %T cannot be used with Operation %v", *new(T), op)
	}
	// Rank is a cgo call, so make it only when the lengths differ.
	if len(dest) != len(orig) && o.Rank() == root {
		return fmt.Errorf("Reduce: dest has length %d, orig has length %d", len(dest), len(orig))
	}
	if len(orig) > maxCount {
		return fmt.Errorf("Reduce: %d elements is over the limit of %d per call", len(orig), maxCount)
	}
	C.MPI_Reduce(unsafe.Pointer(unsafe.SliceData(orig)), unsafe.Pointer(unsafe.SliceData(dest)), C.int(len(orig)), c_datatype, ops[op], C.int(root), o.comm)
	return nil
}

// Allreduce applies op to orig across all processes and writes the result
// into dest on every process. dest and orig must be different slices of the
// same length, and that length must be the same on every process.
//
// Returns an error if op is not valid for the data type, if the lengths of dest
// and orig differ, or if they are over math.MaxInt32. A process that returns an error takes no part in the
// reduction, which can leave the others waiting for it.
func (o *Communicator) Allreduce[T goTypes](dest, orig []T, op Op) error {
	c_datatype, valid_for_op := getDataTypeAndValidate[T](op)
	if !valid_for_op {
		return fmt.Errorf("DataType %T cannot be used with Operation %v", *new(T), op)
	}
	if len(dest) != len(orig) {
		return fmt.Errorf("Allreduce: dest has length %d, orig has length %d", len(dest), len(orig))
	}
	if len(orig) > maxCount {
		return fmt.Errorf("Allreduce: %d elements is over the limit of %d per call", len(orig), maxCount)
	}
	C.MPI_Allreduce(unsafe.Pointer(unsafe.SliceData(orig)), unsafe.Pointer(unsafe.SliceData(dest)), C.int(len(orig)), c_datatype, ops[op], o.comm)
	return nil
}

// Send sends vals to processor toID with the given tag.
func (o *Communicator) Send[T goTypes](vals []T, toID int, tag int) {
	C.MPI_Send(unsafe.Pointer(unsafe.SliceData(vals)), cCount(len(vals)), dataTypeOf[T](), C.int(toID), C.int(tag), o.comm)
}

// RecvPrealloc receives into the preallocated slice vals from processor
// fromID with the given tag, and returns the resulting Status.
func (o *Communicator) RecvPrealloc[T goTypes](vals []T, fromID int, tag int) Status {
	status := Status{}
	C.MPI_Recv(unsafe.Pointer(unsafe.SliceData(vals)), cCount(len(vals)), dataTypeOf[T](), C.int(fromID), C.int(tag), o.comm, &status.mpiStatus)
	return status
}

// Recv allocates and returns a slice received from processor fromID
// with the given tag. It panics if the message is not a whole number of T,
// leaving it to be received as another type.
func (o *Communicator) Recv[T goTypes](fromID int, tag int) ([]T, Status) {
	buf := makeBuf[T](o.Probe(fromID, tag))
	status := o.RecvPrealloc(buf, fromID, tag)
	return buf, status
}

// SendOne sends a single value to processor toID with the given tag.
func (o *Communicator) SendOne[T goTypes](v T, toID int, tag int) {
	C.MPI_Send(unsafe.Pointer(&v), 1, dataTypeOf[T](), C.int(toID), C.int(tag), o.comm)
}

// RecvOne receives a single value from processor fromID with the given tag.
func (o *Communicator) RecvOne[T goTypes](fromID, tag int) (T, Status) {
	var v T
	status := Status{}
	C.MPI_Recv(unsafe.Pointer(&v), 1, dataTypeOf[T](), C.int(fromID), C.int(tag), o.comm, &status.mpiStatus)
	return v, status
}

// Iprobe reports whether a message from source with the given tag is available
// without blocking. It returns true and the message Status if a message is
// waiting, or false and a zero Status if not.
func (o *Communicator) Iprobe(source, tag int) (bool, Status) {
	var s Status
	var b C.int

	C.MPI_Iprobe(C.int(source), C.int(tag), o.comm, &b, &s.mpiStatus)
	return b == 1, s
}
