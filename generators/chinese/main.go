// Generates labelled Chinese CAPTCHA images with base64Captcha's Chinese
// driver: four characters on a 180x60 image, drawn from the library's built-in
// set of the 500 most common Han characters with the bundled wqy-microhei font.
//
// Usage: generate --count=1000 --out=/data [--seed=42]
//
// Each image is written as "<index>_<code>.png" and listed in "labels.csv"
// (columns: filename,label) inside the output directory.

// Since Go 1.24 rand.Seed does nothing unless this setting is off, and the
// library can only be made reproducible by seeding the global source.
//
//go:debug randseednop=0
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"image/color"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/mojocn/base64Captcha"
)

const length = 4

func run() error {
	count := flag.Int("count", 0, "number of images")
	out := flag.String("out", "", "output directory")
	seed := flag.Int64("seed", 0, "random seed")
	flag.Parse()
	if *count < 1 || *out == "" {
		return fmt.Errorf("usage: generate --count=N --out=DIR [--seed=N]")
	}

	// The library takes all of its rendering randomness from the global
	// math/rand source; seeding it fixes the noise, colours and glyph sizes. A
	// separate source draws the text, so the codes are reproducible too.
	rand.Seed(*seed)
	text := rand.New(rand.NewSource(*seed))

	pool := []rune(base64Captcha.TxtChineseCharaters)
	white := &color.RGBA{R: 255, G: 255, B: 255, A: 255}
	driver := base64Captcha.NewDriverChinese(
		60, 180, 0,
		base64Captcha.OptionShowHollowLine|base64Captcha.OptionShowSineLine,
		length, "", white, nil,
		[]string{"wqy-microhei.ttc"},
	)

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
		runes := make([]rune, length)
		for j := range runes {
			runes[j] = pool[text.Intn(len(pool))]
		}
		code := string(runes)

		name := fmt.Sprintf("%07d_%s.png", i, code)
		item, err := driver.DrawCaptcha(code)
		if err != nil {
			return err
		}
		file, err := os.Create(filepath.Join(*out, name))
		if err != nil {
			return err
		}
		if _, err := item.WriteTo(file); err != nil {
			return err
		}
		if err := file.Close(); err != nil {
			return err
		}
		if err := labels.Write([]string{name, code}); err != nil {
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
