// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mpi

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

const (
	tol    = 1e-10
	tolF32 = 1e-5
)


var opNames = [len(ops)]string{
	"sum", "min", "max", "prod",
	"land", "lor", "lxor",
	"band", "bor", "bxor",
}

// setSlice sets x[rank] = rankVal and all other elements to fillVal.
func setSlice[T goTypes](x []T, rank int, rankVal, fillVal T) {
	for i := range x {
		if i == rank {
			x[i] = rankVal
		} else {
			x[i] = fillVal
		}
	}
}

// valEqual compares two values with type-appropriate equality.
func valEqual[T goTypes](a, b T) bool {
	switch x := any(a).(type) {
	case float32:
		return math.Abs(float64(x)-float64(any(b).(float32))) <= tolF32
	case float64:
		return math.Abs(x-any(b).(float64)) <= tol
	case complex64:
		bv := any(b).(complex64)
		return math.Abs(float64(real(x))-float64(real(bv))) <= tolF32 &&
			math.Abs(float64(imag(x))-float64(imag(bv))) <= tolF32
	case complex128:
		bv := any(b).(complex128)
		return math.Abs(real(x)-real(bv)) <= tol &&
			math.Abs(imag(x)-imag(bv)) <= tol
	default:
		return a == b
	}
}

// slicesEqual compares two slices element-wise using valEqual.
func slicesEqual[T goTypes](a, b []T) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !valEqual(a[i], b[i]) {
			return false
		}
	}
	return true
}

func chkStatus(s Status, source, tag int) bool {
	return s.Source() == source && s.Tag() == tag
}

// testBcast verifies Bcast distributes {1,2,3,4} from root to all ranks.
func testBcast[T goTypes](t *testing.T, A *Communicator, root int) {
	t.Helper()
	b := make([]T, 4)
	exp := []T{T(1), T(2), T(3), T(4)}
	if A.Rank() == root {
		copy(b, exp)
	}
	A.Bcast(b, root)
	if !slicesEqual(b, exp) {
		t.Errorf("got %v, want %v", b, exp)
	}
}

// testReduceOp runs a single reduce op and checks the result at root.
// A nil or empty expRoot means the op is invalid or not checked for this type.
func testReduceOp[T goTypes](t *testing.T, A *Communicator, op Op, root int, x, expRoot []T) {
	t.Helper()
	res := make([]T, len(x))
	err := A.Reduce(res, x, op, root)
	valid := isValidDataTypeForOp[T](op)
	if err != nil {
		if valid {
			t.Errorf("unexpected error for valid op: %v", err)
		}
		return
	}
	if !valid {
		t.Errorf("no error for invalid op")
		return
	}
	if A.Rank() == root && len(expRoot) > 0 && !slicesEqual(res, expRoot) {
		t.Errorf("got %v, want %v", res, expRoot)
	}
}

// testAllreduceOp runs a single allreduce op and checks the result on all ranks.
// A nil or empty exp means the op is invalid or not checked for this type.
func testAllreduceOp[T goTypes](t *testing.T, A *Communicator, op Op, x, exp []T) {
	t.Helper()
	res := make([]T, len(x))
	err := A.Allreduce(res, x, op)
	valid := isValidDataTypeForOp[T](op)
	if err != nil {
		if valid {
			t.Errorf("unexpected error for valid op: %v", err)
		}
		return
	}
	if !valid {
		t.Errorf("no error for invalid op")
		return
	}
	if len(exp) > 0 && !slicesEqual(res, exp) {
		t.Errorf("got %v, want %v", res, exp)
	}
}

// signedResults returns expected reduce/allreduce results for signed integer types.
// The pattern is identical across int8, int16, int32, int64 since the test values
// (-1 fill, rank+1 for rank slot) produce the same relative results.
func signedResults[T interface{ int8 | int16 | int32 | int64 }]() [10][]T {
	return [10][]T{
		{-2, -1, 0, 1},   // OpSum
		{-1, -1, -1, -1}, // OpMin
		{1, 2, 3, 4},     // OpMax
		{-1, -2, -3, -4}, // OpProd
		{1, 1, 1, 1},     // OpLand
		{1, 1, 1, 1},     // OpLor
		{0, 0, 0, 0},     // OpLxor
		{1, 2, 3, 4},     // OpBand
		{-1, -1, -1, -1}, // OpBor
		{-2, -3, -4, -5}, // OpBxor
	}
}

// unsignedResults returns expected reduce/allreduce results for unsigned integer types.
// Uses MaxType (^T(0)) as the fill value.
func unsignedResults[T interface{ byte | uint16 | uint32 | uint64 }]() [10][]T {
	max := ^T(0)
	return [10][]T{
		{max - 1, max, 0, 1},                  // OpSum
		{1, 2, 3, 4},                           // OpMin
		{max, max, max, max},                   // OpMax
		{max, max - 1, max - 2, max - 3},       // OpProd
		{1, 1, 1, 1},                           // OpLand
		{1, 1, 1, 1},                           // OpLor
		{0, 0, 0, 0},                           // OpLxor
		{1, 2, 3, 4},                           // OpBand
		{max, max, max, max},                   // OpBor
		{max - 1, max - 2, max - 3, max - 4},  // OpBxor
	}
}

// floatResults returns expected reduce/allreduce results for float types.
// Logical and bitwise ops are invalid for floats; their entries are nil.
func floatResults[T interface{ float32 | float64 }]() [10][]T {
	return [10][]T{
		{-2, -1, 0, 1},   // OpSum
		{-1, -1, -1, -1}, // OpMin
		{1, 2, 3, 4},     // OpMax
		{-1, -2, -3, -4}, // OpProd
		nil, nil, nil, nil, nil, nil, // OpLand–OpBxor invalid
	}
}

func bcast(A *Communicator) func(*testing.T) {
	return func(t *testing.T) {
		root := 3
		for _, tc := range []struct {
			name string
			run  func()
		}{
			{"int8",    func() { testBcast[int8](t, A, root) }},
			{"byte",    func() { testBcast[byte](t, A, root) }},
			{"int16",   func() { testBcast[int16](t, A, root) }},
			{"uint16",  func() { testBcast[uint16](t, A, root) }},
			{"int32",   func() { testBcast[int32](t, A, root) }},
			{"uint32",  func() { testBcast[uint32](t, A, root) }},
			{"int64",   func() { testBcast[int64](t, A, root) }},
			{"uint64",  func() { testBcast[uint64](t, A, root) }},
			{"float32", func() { testBcast[float32](t, A, root) }},
			{"float64", func() { testBcast[float64](t, A, root) }},
			{"complex64",  func() { testBcast[complex64](t, A, root) }},
			{"complex128", func() { testBcast[complex128](t, A, root) }},
		} {
			t.Run(tc.name, func(*testing.T) { tc.run() })
			A.Barrier()
		}
	}
}

func reduce(A *Communicator) func(*testing.T) {
	root := 3
	return func(t *testing.T) {
		rank := int(A.Rank())

		xi8 := make([]int8, 4)
		setSlice(xi8, rank, int8(rank+1), int8(-1))
		xb := make([]byte, 4)
		setSlice(xb, rank, byte(rank+1), ^byte(0))
		xi16 := make([]int16, 4)
		setSlice(xi16, rank, int16(rank+1), int16(-1))
		xu16 := make([]uint16, 4)
		setSlice(xu16, rank, uint16(rank+1), ^uint16(0))
		xi32 := make([]int32, 4)
		setSlice(xi32, rank, int32(rank+1), int32(-1))
		xu32 := make([]uint32, 4)
		setSlice(xu32, rank, uint32(rank+1), ^uint32(0))
		xi64 := make([]int64, 4)
		setSlice(xi64, rank, int64(rank+1), int64(-1))
		xu64 := make([]uint64, 4)
		setSlice(xu64, rank, uint64(rank+1), ^uint64(0))
		xf32 := make([]float32, 4)
		setSlice(xf32, rank, float32(rank+1), float32(-1))
		xf64 := make([]float64, 4)
		setSlice(xf64, rank, float64(rank+1), float64(-1))
		xc64 := make([]complex64, 4)
		setSlice(xc64, rank, complex(float32(rank+1), float32(rank+1)/10), complex64(-1-1i))
		xc128 := make([]complex128, 4)
		setSlice(xc128, rank, complex(float64(rank+1), float64(rank+1)/10), complex128(-1-1i))

		ri8 := signedResults[int8]()
		rb := unsignedResults[byte]()
		ri16 := signedResults[int16]()
		ru16 := unsignedResults[uint16]()
		ri32 := signedResults[int32]()
		ru32 := unsignedResults[uint32]()
		ri64 := signedResults[int64]()
		ru64 := unsignedResults[uint64]()
		rf32 := floatResults[float32]()
		rf64 := floatResults[float64]()
		rc64 := [10][]complex64{
			{-2 - 2.9i, -1 - 2.8i, -2.7i, 1 - 2.6i},
			nil, nil,
			{2.2 - 1.8i, 4.4 - 3.6i, 6.6 - 5.4i, 8.8 - 7.2i},
			nil, nil, nil, nil, nil, nil,
		}
		rc128 := [10][]complex128{
			{-2 - 2.9i, -1 - 2.8i, -2.7i, 1 - 2.6i},
			nil, nil,
			{2.2 - 1.8i, 4.4 - 3.6i, 6.6 - 5.4i, 8.8 - 7.2i},
			nil, nil, nil, nil, nil, nil,
		}

		for opidx := range ops {
			op := Op(opidx)
			t.Run(opNames[opidx], func(t *testing.T) {
				for _, tc := range []struct {
					name string
					run  func()
				}{
					{"int8",    func() { testReduceOp(t, A, op, root, xi8, ri8[opidx]) }},
					{"byte",    func() { testReduceOp(t, A, op, root, xb, rb[opidx]) }},
					{"int16",   func() { testReduceOp(t, A, op, root, xi16, ri16[opidx]) }},
					{"uint16",  func() { testReduceOp(t, A, op, root, xu16, ru16[opidx]) }},
					{"int32",   func() { testReduceOp(t, A, op, root, xi32, ri32[opidx]) }},
					{"uint32",  func() { testReduceOp(t, A, op, root, xu32, ru32[opidx]) }},
					{"int64",   func() { testReduceOp(t, A, op, root, xi64, ri64[opidx]) }},
					{"uint64",  func() { testReduceOp(t, A, op, root, xu64, ru64[opidx]) }},
					{"float32", func() { testReduceOp(t, A, op, root, xf32, rf32[opidx]) }},
					{"float64", func() { testReduceOp(t, A, op, root, xf64, rf64[opidx]) }},
					{"complex64",  func() { testReduceOp(t, A, op, root, xc64, rc64[opidx]) }},
					{"complex128", func() { testReduceOp(t, A, op, root, xc128, rc128[opidx]) }},
				} {
					t.Run(tc.name, func(*testing.T) { tc.run() })
					A.Barrier()
				}
			})
		}
	}
}

func allreduce(A *Communicator) func(*testing.T) {
	return func(t *testing.T) {
		rank := int(A.Rank())

		xi8 := make([]int8, 4)
		setSlice(xi8, rank, int8(rank+1), int8(-1))
		xb := make([]byte, 4)
		setSlice(xb, rank, byte(rank+1), ^byte(0))
		xi16 := make([]int16, 4)
		setSlice(xi16, rank, int16(rank+1), int16(-1))
		xu16 := make([]uint16, 4)
		setSlice(xu16, rank, uint16(rank+1), ^uint16(0))
		xi32 := make([]int32, 4)
		setSlice(xi32, rank, int32(rank+1), int32(-1))
		xu32 := make([]uint32, 4)
		setSlice(xu32, rank, uint32(rank+1), ^uint32(0))
		xi64 := make([]int64, 4)
		setSlice(xi64, rank, int64(rank+1), int64(-1))
		xu64 := make([]uint64, 4)
		setSlice(xu64, rank, uint64(rank+1), ^uint64(0))
		xf32 := make([]float32, 4)
		setSlice(xf32, rank, float32(rank+1), float32(-1))
		xf64 := make([]float64, 4)
		setSlice(xf64, rank, float64(rank+1), float64(-1))
		xc64 := make([]complex64, 4)
		setSlice(xc64, rank, complex(float32(rank+1), float32(rank+1)/10), complex64(-1-1i))
		xc128 := make([]complex128, 4)
		setSlice(xc128, rank, complex(float64(rank+1), float64(rank+1)/10), complex128(-1-1i))

		ri8 := signedResults[int8]()
		rb := unsignedResults[byte]()
		ri16 := signedResults[int16]()
		ru16 := unsignedResults[uint16]()
		ri32 := signedResults[int32]()
		ru32 := unsignedResults[uint32]()
		ri64 := signedResults[int64]()
		ru64 := unsignedResults[uint64]()
		rf32 := floatResults[float32]()
		rf64 := floatResults[float64]()
		rc64 := [10][]complex64{
			{-2 - 2.9i, -1 - 2.8i, -2.7i, 1 - 2.6i},
			nil, nil,
			{2.2 - 1.8i, 4.4 - 3.6i, 6.6 - 5.4i, 8.8 - 7.2i},
			nil, nil, nil, nil, nil, nil,
		}
		rc128 := [10][]complex128{
			{-2 - 2.9i, -1 - 2.8i, -2.7i, 1 - 2.6i},
			nil, nil,
			{2.2 - 1.8i, 4.4 - 3.6i, 6.6 - 5.4i, 8.8 - 7.2i},
			nil, nil, nil, nil, nil, nil,
		}

		for opidx := range ops {
			op := Op(opidx)
			t.Run(opNames[opidx], func(t *testing.T) {
				for _, tc := range []struct {
					name string
					run  func()
				}{
					{"int8",    func() { testAllreduceOp(t, A, op, xi8, ri8[opidx]) }},
					{"byte",    func() { testAllreduceOp(t, A, op, xb, rb[opidx]) }},
					{"int16",   func() { testAllreduceOp(t, A, op, xi16, ri16[opidx]) }},
					{"uint16",  func() { testAllreduceOp(t, A, op, xu16, ru16[opidx]) }},
					{"int32",   func() { testAllreduceOp(t, A, op, xi32, ri32[opidx]) }},
					{"uint32",  func() { testAllreduceOp(t, A, op, xu32, ru32[opidx]) }},
					{"int64",   func() { testAllreduceOp(t, A, op, xi64, ri64[opidx]) }},
					{"uint64",  func() { testAllreduceOp(t, A, op, xu64, ru64[opidx]) }},
					{"float32", func() { testAllreduceOp(t, A, op, xf32, rf32[opidx]) }},
					{"float64", func() { testAllreduceOp(t, A, op, xf64, rf64[opidx]) }},
					{"complex64",  func() { testAllreduceOp(t, A, op, xc64, rc64[opidx]) }},
					{"complex128", func() { testAllreduceOp(t, A, op, xc128, rc128[opidx]) }},
				} {
					t.Run(tc.name, func(*testing.T) { tc.run() })
					A.Barrier()
				}
			})
		}
	}
}

// panicText returns what f panics with, as text, or "" if it does not panic.
func panicText(f func()) (s string) {
	defer func() {
		if p := recover(); p != nil {
			s = fmt.Sprint(p)
		}
	}()
	f()
	return ""
}

// panics reports whether f panics.
func panics(f func()) bool { return panicText(f) != "" }

func TestCCount(t *testing.T) {
	for _, n := range []int{0, 1, maxCount} {
		if got := int(cCount(n)); got != n {
			t.Errorf("cCount(%d) = %d", n, got)
		}
	}
	// 1<<32 + 5 would wrap around to 5.
	for _, n := range []int{maxCount + 1, 1 << 32, 1<<32 + 5} {
		if !panics(func() { cCount(n) }) {
			t.Errorf("cCount(%d) did not panic", n)
		}
	}
}

// TestReduceDataTypes checks that only bytes change type in a reduction.
func TestReduceDataTypes(t *testing.T) {
	for i := range mpiDataTypes {
		differs := mpiDataTypes[i] != reduceDataTypes[i]
		if want := dataType(i) == dtByte; differs != want {
			t.Errorf("dataType %d: differs = %t, want %t", i, differs, want)
		}
	}
	if dt, _ := getDataTypeAndValidate[byte](OpSum); dt != reduceDataTypes[dtByte] {
		t.Error("reductions do not use reduceDataTypes")
	}
}

func TestMPI(t *testing.T) {
	m, _ := Start()
	defer m.Stop()
	if m.WorldSize() < 4 {
		t.Fatal("These tests require 4 processors (are you running with mpirun?)\n")
	}

	A := m.NewCommunicator([]int{0, 1, 2, 3})

	t.Run("Bcast", bcast(A))
	A.Barrier()
	t.Run("Reduce", reduce(A))
	A.Barrier()
	t.Run("Allreduce", allreduce(A))
	A.Barrier()

	t.Run("Reduce with nil dest off root", func(t *testing.T) {
		for root := range A.Size() {
			var dest []int64
			if A.Rank() == root {
				dest = make([]int64, 3)
			}
			if err := A.Reduce(dest, []int64{1, 2, 3}, OpSum, root); err != nil {
				t.Errorf("root %d: unexpected error: %v", root, err)
			}
			if want := []int64{4, 8, 12}; A.Rank() == root && !slicesEqual(dest, want) {
				t.Errorf("root %d: got %v, want %v", root, dest, want)
			}
		}
	})
	A.Barrier()

	// A length error on one rank can leave the others waiting, so check it on a
	// communicator that holds only rank 0. Every rank must help create it.
	self := m.NewCommunicator([]int{0})
	t.Run("mismatched lengths", func(t *testing.T) {
		if m.WorldRank() != 0 {
			return
		}
		backing := []int64{1, 777, 888, 999}
		for _, n := range [][2]int{{4, 1}, {1, 4}, {0, 4}, {4, 0}} { // len(dest), len(orig)
			dest, orig := make([]int64, n[0]), backing[:n[1]]
			if err := self.Allreduce(dest, orig, OpSum); err == nil {
				t.Errorf("Allreduce with dest %d, orig %d: no error, dest = %v", n[0], n[1], dest)
			}
			if err := self.Reduce(dest, orig, OpSum, 0); err == nil {
				t.Errorf("Reduce with dest %d, orig %d: no error, dest = %v", n[0], n[1], dest)
			}
		}
	})
	A.Barrier()

	t.Run("too many elements", func(t *testing.T) {
		if m.WorldRank() != 0 {
			return
		}
		// Never written to, so it takes address space but almost no memory.
		big := make([]byte, maxCount+1)
		for name, call := range map[string]func(){
			"Send":         func() { self.Send(big, 0, 8) },
			"RecvPrealloc": func() { self.RecvPrealloc(big, 0, 8) },
			"Bcast":        func() { self.Bcast(big, 0) },
			"Matched":      func() { new(MatchedMessage).RecvPrealloc(big) },
		} {
			if !panics(call) {
				t.Errorf("%s: no panic", name)
			}
		}
		if err := self.Reduce(big, big, OpBor, 0); err == nil {
			t.Error("Reduce: no error")
		}
		if err := self.Allreduce(big, big, OpBor); err == nil {
			t.Error("Allreduce: no error")
		}
	})
	A.Barrier()

	t.Run("SendFloat64s/RecvFloat64s", func(t *testing.T) {
		if A.Rank() == 0 {
			s := []float64{123, 123, 123, 123}
			for k := 1; k <= 3; k++ {
				A.Send(s, k, 1)
			}
		} else {
			y, s := A.Recv[float64](0, 1)
			if !chkStatus(s, 0, 1) {
				t.Errorf("unexpected status: source %d tag %d", s.Source(), s.Tag())
			}
			if !slicesEqual(y, []float64{123, 123, 123, 123}) {
				t.Errorf("got %v, want %v", y, []float64{123, 123, 123, 123})
			}
		}
	})
	A.Barrier()

	t.Run("SendInt64s/RecvInt64s", func(t *testing.T) {
		if A.Rank() == 0 {
			s := []int64{123, 123, 123, 123}
			for k := 1; k <= 3; k++ {
				A.Send(s, k, 2)
			}
		} else {
			y, s := A.Recv[int64](0, 2)
			if !slicesEqual(y, []int64{123, 123, 123, 123}) {
				t.Errorf("got %v, want %v", y, []int64{123, 123, 123, 123})
			}
			if !chkStatus(s, 0, 2) {
				t.Errorf("unexpected status: source %d tag %d", s.Source(), s.Tag())
			}
		}
	})
	A.Barrier()

	t.Run("SendInt64/RecvInt64", func(t *testing.T) {
		if A.Rank() == 0 {
			for k := 1; k <= 3; k++ {
				A.SendOne(int64(k*111), k, 3)
			}
		} else {
			res, s := A.RecvOne[int64](0, 3)
			exp := int64(111 * A.Rank())
			if res != exp {
				t.Errorf("got %d, want %d", res, exp)
			}
			if !chkStatus(s, 0, 3) {
				t.Errorf("unexpected status: source %d tag %d", s.Source(), s.Tag())
			}
		}
	})
	A.Barrier()

	t.Run("SendBytes/RecvBytes", func(t *testing.T) {
		if A.Rank() == 0 {
			for k := 1; k <= 3; k++ {
				A.Send(fmt.Appendf(nil, "Hello Rank %d!", k), k, 4)
			}
		} else {
			res := make([]byte, 13)
			exp := fmt.Sprintf("Hello Rank %d!", A.Rank())
			s := A.RecvPrealloc(res, 0, 4)
			if string(res) != exp {
				t.Errorf("got %s, want %s", res, exp)
			}
			if !chkStatus(s, 0, 4) {
				t.Errorf("unexpected status: source %d tag %d", s.Source(), s.Tag())
			}
		}
	})
	A.Barrier()

	t.Run("Probe", func(t *testing.T) {
		if A.Rank() == 3 {
			vals := []int64{1, 4, 9}
			for k := range 3 {
				A.Send(vals, k, 6)
			}
		} else {
			s := A.Probe(3, 6)
			if src := s.Source(); src != 3 {
				t.Errorf("Source: got %d, want 3", src)
			}
			if n := s.Count[int64](); n != 3 {
				t.Errorf("Count: got %d, want 3", n)
			}
		}
	})

	t.Run("Iprobe", func(t *testing.T) {
		if A.Rank() == 1 {
			if b, _ := A.Iprobe(3, 0); b {
				t.Errorf("Iprobe: got true, want false")
			}
		}
		if A.Rank() == 3 {
			vals := []int64{1, 4, 9}
			for k := range 3 {
				A.Send(vals, k, 6)
			}
		} else {
			if b, _ := A.Iprobe(3, AnyTag); !b {
				t.Errorf("Iprobe(3, AnyTag): got false, want true")
			}
			if b, _ := A.Iprobe(AnySource, 6); !b {
				t.Errorf("Iprobe(AnySource, 6): got false, want true")
			}
			if b, _ := A.Iprobe(AnySource, AnyTag); !b {
				t.Errorf("Iprobe(AnySource, AnyTag): got false, want true")
			}
			b, s := A.Iprobe(3, 6)
			if !b {
				t.Errorf("Iprobe(3, 6): got false, want true")
			}
			if src := s.Source(); src != 3 {
				t.Errorf("Source: got %d, want 3", src)
			}
			if n := s.Count[int64](); n != 3 {
				t.Errorf("Count: got %d, want 3", n)
			}
		}
	})
	A.Barrier()

	t.Run("IsMember and Free", func(t *testing.T) {
		c := m.NewCommunicator([]int{0, 2})
		want := m.WorldRank() == 0 || m.WorldRank() == 2
		if got := c.IsMember(); got != want {
			t.Fatalf("IsMember: got %t, want %t", got, want)
		}
		if want {
			sum := make([]int64, 1)
			if err := c.Allreduce(sum, []int64{int64(m.WorldRank())}, OpSum); err != nil || sum[0] != 2 {
				t.Errorf("Allreduce: got %d, %v, want 2", sum[0], err)
			}
		}
		c.Free() // does nothing for non-members
		if c.IsMember() {
			t.Error("IsMember after Free: got true")
		}
		c.Free() // a second call does nothing

		w := m.NewCommunicator(nil)
		w.Free() // the world communicator cannot be freed
		if !w.IsMember() || w.Size() != m.WorldSize() {
			t.Error("the world communicator is unusable after Free")
		}
	})
	A.Barrier()

	t.Run("Free releases resources", func(t *testing.T) {
		// Open MPI aborts the job at about 65,000 live communicators.
		for range 70_000 {
			m.NewCommunicator([]int{0, 1}).Free()
		}
	})
	A.Barrier()

	t.Run("WorldRank", func(t *testing.T) {
		if m.WorldRank() != int(A.Rank()) {
			t.Errorf("got %d, want %d", m.WorldRank(), A.Rank())
		}
	})
	A.Barrier()

	t.Run("WorldSize", func(t *testing.T) {
		if m.WorldSize() != 4 {
			t.Errorf("got %d, want 4", m.WorldSize())
		}
	})
	A.Barrier()

	t.Run("MaxTag", func(t *testing.T) {
		tag, err := m.NewCommunicator(nil).MaxTag()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		// A was built from a rank list, and must report the same limit.
		if sub, err := A.MaxTag(); err != nil || sub != tag {
			t.Errorf("rank-list communicator: got %d, %v, want %d", sub, err, tag)
		}
		// The MPI standard guarantees at least 32767, and tags are C ints.
		if tag < 32767 || tag > math.MaxInt32 {
			t.Errorf("got %d, want a value in [32767, %d]", tag, math.MaxInt32)
		}
		// Every rank must report the same value.
		in := []int64{int64(tag)}
		lo, hi := make([]int64, 1), make([]int64, 1)
		if err := A.Allreduce(lo, in, OpMin); err != nil {
			t.Fatal(err)
		}
		if err := A.Allreduce(hi, in, OpMax); err != nil {
			t.Fatal(err)
		}
		if lo[0] != hi[0] {
			t.Errorf("ranks disagree: min %d, max %d", lo[0], hi[0])
		}
	})
	A.Barrier()

	t.Run("WorldTime", func(t *testing.T) {
		t1 := m.WorldTime()
		t2 := m.WorldTime()
		if t2 < t1 {
			t.Errorf("WorldTime not monotonic: %f < %f", t2, t1)
		}
	})
	A.Barrier()

	t.Run("Recv of a partial element", func(t *testing.T) {
		const want = "is not a whole number of int32"
		switch A.Rank() {
		case 0:
			A.Send([]byte{1, 2, 3}, 1, 9)
			A.Send([]byte{4, 5, 6}, 1, 9)
		case 1:
			if n := A.Probe(0, 9).Count[int32](); n != -1 {
				t.Errorf("Count: got %d, want -1", n)
			}
			if msg := panicText(func() { A.Recv[int32](0, 9) }); !strings.Contains(msg, want) {
				t.Errorf("Recv: panic text %q, want %q", msg, want)
			}
			// The message must still be there to receive.
			if b, _ := A.Recv[byte](0, 9); !slicesEqual(b, []byte{1, 2, 3}) {
				t.Errorf("Recv: got %v, want [1 2 3]", b)
			}
			m := A.Mprobe(0, 9)
			if msg := panicText(func() { m.Recv[int32]() }); !strings.Contains(msg, want) {
				t.Errorf("matched Recv: panic text %q, want %q", msg, want)
			}
			if b, _ := m.Recv[byte](); !slicesEqual(b, []byte{4, 5, 6}) {
				t.Errorf("matched Recv: got %v, want [4 5 6]", b)
			}
		}
	})
	A.Barrier()

	t.Run("Mrecv", func(t *testing.T) {
		if A.Rank() == 0 {
			s := []float64{1, 2, 3, 4}
			for k := 1; k <= 3; k++ {
				A.Send(s, k, 7)
			}
		} else {
			y, s := A.Mrecv[float64](0, 7)
			if !slicesEqual(y, []float64{1, 2, 3, 4}) {
				t.Errorf("got %v, want %v", y, []float64{1, 2, 3, 4})
			}
			if !chkStatus(s, 0, 7) {
				t.Errorf("unexpected status: source %d tag %d", s.Source(), s.Tag())
			}
		}
	})
}

// TestRestart must stay last: MPI cannot be used in this process afterward.
func TestRestart(t *testing.T) {
	if m, err := Start(); err == nil { // TestMPI was filtered out
		m.Stop()
	}
	if _, err := Start(); err == nil {
		t.Error("Start after Stop: no error")
	}
	if _, err := StartThreaded(); err == nil {
		t.Error("StartThreaded after Stop: no error")
	}
}
