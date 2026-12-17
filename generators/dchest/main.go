// Generates labelled dchest/captcha images with the library's defaults:
// six digits on a 240x80 image.
//
// Usage: generate --count=1000 --out=/data [--seed=42]
//
// Each image is written as "<index>_<code>.png" and listed in "labels.csv"
// (columns: filename,label) inside the output directory.
package main

import (
	"encoding/binary"
	"encoding/csv"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	_ "unsafe" // for go:linkname

	"github.com/dchest/captcha"
)

// The library distorts each image with a generator keyed by a secret it reads
// from the operating system at start-up. Replacing that key with one derived
// from the seed makes a dataset reproducible without modifying the library.
//
//go:linkname rngKey github.com/dchest/captcha.rngKey
var rngKey [32]byte

func run() error {
	count := flag.Int("count", 0, "number of images")
	out := flag.String("out", "", "output directory")
	seed := flag.Int64("seed", 0, "random seed")
	flag.Parse()
	if *count < 1 || *out == "" {
		return fmt.Errorf("usage: generate --count=N --out=DIR [--seed=N]")
	}

	random := rand.New(rand.NewSource(*seed))
	for i := 0; i < len(rngKey); i += 8 {
		binary.LittleEndian.PutUint64(rngKey[i:], random.Uint64())
	}

	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	labelsFile, err := os.Create(filepath.Join(*out, "labels.csv"))
	if err != nil {
		return err
	}
	defer labelsFile.Close()
	labels := csv.NewWriter(labelsFile)
	if err := labels.Write([]string{"filename", "label"}); err != nil {
		return err
	}

	for i := 0; i < *count; i++ {
		digits := make([]byte, captcha.DefaultLen)
		code := make([]byte, len(digits))
		for j := range digits {
			digits[j] = byte(random.Intn(10))
			code[j] = '0' + digits[j]
		}

		name := fmt.Sprintf("%07d_%s.png", i, code)
		file, err := os.Create(filepath.Join(*out, name))
		if err != nil {
			return err
		}
		image := captcha.NewImage(fmt.Sprint(i), digits, captcha.StdWidth, captcha.StdHeight)
		if _, err := image.WriteTo(file); err != nil {
			return err
		}
		if err := file.Close(); err != nil {
			return err
		}
		if err := labels.Write([]string{name, string(code)}); err != nil {
			return err
		}
	}

	labels.Flush()
	return labels.Error()
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
