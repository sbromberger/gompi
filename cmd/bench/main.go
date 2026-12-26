// Fixed-iteration two-rank microbenchmarks: every rank runs identical counts.
package main

import (
	"fmt"
	"os"
	"runtime"
	"time"

	mpi "github.com/sbromberger/gompi"
)

func main() {
	m, err := mpi.Start()
	if err != nil {
		panic(err)
	}
	defer m.Stop()
	o := m.NewCommunicator(nil)
	me := o.Rank()
	peer := 1 - me
	const n = 200000
	var sinkI int
	buf := make([]float64, 1)
	big := make([]float64, 4096)
	in, out := make([]float64, 1), make([]float64, 1)

	run := func(name string, n int, f func()) {
		for range n / 10 {
			f()
		}
		o.Barrier()
		var a, b runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&a)
		t := time.Now()
		for range n {
			f()
		}
		d := time.Since(t)
		runtime.ReadMemStats(&b)
		if me == 0 {
			fmt.Printf("%s,%s,%.1f,%.2f,%.1f\n", os.Args[1], name,
				float64(d.Nanoseconds())/float64(n),
				float64(b.Mallocs-a.Mallocs)/float64(n),
				float64(b.TotalAlloc-a.TotalAlloc)/float64(n))
		}
	}
	run("SendOne+RecvOne roundtrip", n, func() {
		if me == 0 {
			o.SendOne(1.5, peer, 1)
			o.RecvOne[float64](peer, 1)
		} else {
			o.RecvOne[float64](peer, 1)
			o.SendOne(1.5, peer, 1)
		}
	})
	pp := func(b []float64) func() {
		return func() {
			if me == 0 {
				o.Send(b, peer, 1)
				o.RecvPrealloc(b, peer, 1)
			} else {
				o.RecvPrealloc(b, peer, 1)
				o.Send(b, peer, 1)
			}
		}
	}
	run("Send+RecvPrealloc 8B roundtrip", n, pp(buf))
	run("Send+RecvPrealloc 32KB roundtrip", n/4, pp(big))
	run("Recv (probe+alloc) 8B roundtrip", n, func() {
		if me == 0 {
			o.Send(buf, peer, 1)
			o.Recv[float64](peer, 1)
		} else {
			o.Recv[float64](peer, 1)
			o.Send(buf, peer, 1)
		}
	})
	run("Mrecv 8B roundtrip", n, func() {
		if me == 0 {
			o.Send(buf, peer, 1)
			o.Mrecv[float64](peer, 1)
		} else {
			o.Mrecv[float64](peer, 1)
			o.Send(buf, peer, 1)
		}
	})
	run("Allreduce 8B", n, func() { o.Allreduce(out, in, mpi.OpSum) }) //nolint:errcheck // benchmark; OpSum is valid for this type
	run("Bcast 8B", n, func() { o.Bcast(buf, 0) })
	run("Iprobe (no message)", n, func() { o.Iprobe(peer, 99) })
	run("Rank", n*5, func() { sinkI += o.Rank() })
}
