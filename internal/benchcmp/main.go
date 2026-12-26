// Command benchcmp compares gompi's speed in the working tree ("new") with its
// speed at another commit ("old"), and prints a Markdown table.
//
//	go run ./internal/benchcmp -base master
//
// It builds the working tree's cmd/bench against both versions and runs them
// in turn on two ranks, so that slow drift in the machine affects both alike.
package main

import (
	"bytes"
	"context"
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

// A time difference counts as a change only if it is at least minChange and
// the middle halves of the two sets of runs do not overlap.
const minChange = 0.05

// samples holds one benchmark's results, one element per run.
type samples struct{ ns, allocs, bytes []float64 }

// results maps benchmark names to samples, and keeps the order they ran in.
type results struct {
	names  []string
	byName map[string]*samples
}

func main() {
	log.SetFlags(0)
	log.SetPrefix("benchcmp: ")
	base := flag.String("base", "master", "commit to compare with")
	length := flag.Duration("time", time.Minute, "how long to run the benchmarks")
	flag.Parse()
	if err := run(*base, *length); err != nil {
		log.Fatal(err)
	}
}

func run(base string, length time.Duration) error {
	tmp, err := os.MkdirTemp("", "benchcmp")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(tmp) }()

	newBin, oldBin := filepath.Join(tmp, "new"), filepath.Join(tmp, "old")
	if err := command(".", "go", "build", "-buildvcs=false", "-o", newBin, "./cmd/bench"); err != nil {
		return err
	}
	src := filepath.Join(tmp, "src")
	if err := checkout(base, src); err != nil {
		return err
	}
	// The old version may lack something the new benchmark calls.
	oldErr := command(src, "go", "build", "-buildvcs=false", "-o", oldBin, "./cmd/bench")

	var before, after results
	for start := time.Now(); len(after.names) == 0 || time.Since(start) < length; {
		if oldErr == nil {
			if err := before.add(oldBin); err != nil {
				return err
			}
		}
		if err := after.add(newBin); err != nil {
			return err
		}
	}

	fmt.Print("### Benchmarks: old vs new\n\n")
	if oldErr != nil {
		log.Print(oldErr)
		fmt.Printf("The benchmarks do not build against `%s`, so there are no old results.\n\n", base)
	}
	report(before, after)
	return nil
}

// checkout writes the library as of commit base to dir, with the working
// tree's cmd/bench in place of its own.
func checkout(base, dir string) error {
	if err := os.Mkdir(dir, 0o755); err != nil {
		return err
	}
	tar := dir + ".tar"
	if err := command(".", "git", "archive", "-o", tar, "--end-of-options", base); err != nil {
		return err
	}
	if err := command(".", "tar", "-xf", tar, "-C", dir); err != nil {
		return err
	}
	bench := filepath.Join(dir, "cmd", "bench")
	if err := os.RemoveAll(bench); err != nil {
		return err
	}
	return os.CopyFS(bench, os.DirFS(filepath.Join("cmd", "bench")))
}

// command runs a program in dir. Its error includes the program's output.
func command(dir, name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Dir = dir
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("%s: %w\n%s", strings.Join(cmd.Args, " "), err, out)
	}
	return nil
}

// add runs a benchmark binary once and records its results.
func (r *results) add(bin string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, "mpirun", "-n", "2", "--oversubscribe", bin, "run")
	cmd.WaitDelay = 5 * time.Second
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("mpirun: %w\n%s", err, &stderr)
	}
	rows, err := csv.NewReader(bytes.NewReader(out)).ReadAll()
	if err != nil {
		return err
	}
	if len(rows) == 0 {
		return fmt.Errorf("%s printed no results", filepath.Base(bin))
	}
	if r.byName == nil {
		r.byName = map[string]*samples{}
	}
	for _, row := range rows { // label, name, ns/op, allocs/op, bytes/op
		if len(row) != 5 {
			return fmt.Errorf("unexpected benchmark output: %q", row)
		}
		s := r.byName[row[1]]
		if s == nil {
			s = &samples{}
			r.byName[row[1]] = s
			r.names = append(r.names, row[1])
		}
		for i, dst := range []*[]float64{&s.ns, &s.allocs, &s.bytes} {
			v, err := strconv.ParseFloat(row[2+i], 64)
			if err != nil {
				return err
			}
			*dst = append(*dst, v)
		}
	}
	return nil
}

func report(before, after results) {
	fmt.Println("| Benchmark | Old ns | New ns | Time | Old allocs | New allocs | Old bytes | New bytes |")
	fmt.Println("|---|--:|--:|---|--:|--:|--:|--:|")
	runs := 0
	for _, name := range after.names {
		n := after.byName[name]
		runs = len(n.ns)
		o := before.byName[name]
		if o == nil {
			fmt.Printf("| %s | | %.1f | | | %.2f | | %.1f |\n", name, median(n.ns), median(n.allocs), median(n.bytes))
			continue
		}
		fmt.Printf("| %s | %.1f | %.1f | %s | %.2f | %s | %.1f | %s |\n", name,
			median(o.ns), median(n.ns), timeChange(o.ns, n.ns),
			median(o.allocs), mark(o.allocs, n.allocs, "%.2f"),
			median(o.bytes), mark(o.bytes, n.bytes, "%.1f"))
	}
	fmt.Printf("\nMedians of %d alternating runs on 2 ranks. A time change is shown only if it is at least %.0f%% "+
		"and stands out from the spread between runs. Shared machines are noisy, so treat times as a hint; "+
		"allocations are reliable.\n", runs, minChange*100)
}

// timeChange describes the change in time, or returns "~" if it may be noise.
func timeChange(before, after []float64) string {
	change := median(after)/median(before) - 1
	apart := quantile(after, 0.25) > quantile(before, 0.75) || quantile(after, 0.75) < quantile(before, 0.25)
	if math.Abs(change) < minChange || !apart {
		return "~"
	}
	word := "slower"
	if change < 0 {
		word = "faster"
	}
	return fmt.Sprintf("**%.0f%% %s**", math.Abs(change)*100, word)
}

// mark formats the median of after, in bold if it differs from that of before.
func mark(before, after []float64, format string) string {
	b, a := fmt.Sprintf(format, median(before)), fmt.Sprintf(format, median(after))
	if a != b {
		return "**" + a + "**"
	}
	return a
}

func median(x []float64) float64 { return quantile(x, 0.5) }

// quantile returns the q quantile of x, interpolating between elements.
func quantile(x []float64, q float64) float64 {
	s := slices.Sorted(slices.Values(x))
	pos := q * float64(len(s)-1)
	i := int(pos)
	if i+1 == len(s) {
		return s[i]
	}
	return s[i] + (pos-float64(i))*(s[i+1]-s[i])
}
