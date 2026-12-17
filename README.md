# omnicaptcha

A research toolkit for training and evaluating text-CAPTCHA recognizers on several open-source generators, with one shared architecture and pipeline.

[![CI](https://github.com/PabloAlaniz/omnicaptcha/actions/workflows/ci.yml/badge.svg)](https://github.com/PabloAlaniz/omnicaptcha/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Every experiment follows the same loop: run an open-source generator to produce labelled images, train a recognizer on them, and score it on images it has never seen. An image goes in and the text comes out. The pieces are shared across CAPTCHA families, so adding a generator means describing its output, not rewriting the pipeline.

## Results

![One image from each family](docs/families.png)

The same `ctc-transformer` was trained separately on each of the eight generator configurations below, with the same command and the default hyperparameters except `--epochs 12`. Each model trained on 120,000 generated images and is scored on 10,000 held-out images (`seed 3000`):

| Family | Generator | Image | Exact match | Pass validation | Character error rate |
|---|---|---|---:|---:|---:|
| `securimage` | Securimage 3.6.6 | 215×80, 6 chars | 99.52 % | 99.66 % | 0.09 % |
| `securimage-3.6.8` | Securimage 3.6.8 | 215×80, 6 chars | 97.74 % | 98.89 % | 0.41 % |
| `gregwar` | Gregwar/Captcha 2.1.1 | 150×40, 5 chars | 94.32 % | 95.37 % | 1.21 % |
| `dchest` | dchest/captcha 1.1.0 | 240×80, 6 digits | 99.98 % | 99.98 % | 0.01 % |
| `lepture` | `captcha` 0.7.1 | 160×60, 4–6 chars | 98.84 % | 98.84 % | 0.23 % |
| `kaptcha` | Kaptcha 2.3.2 | 200×50, 5 chars | 99.99 % | 99.99 % | 0.00 % |
| `svgcaptcha` | svg-captcha 1.4.0 | 150×50, 4 chars | 99.95 % | 99.95 % | 0.01 % |
| `chinese` | base64Captcha 1.3.8 | 180×60, 4 Han chars | 99.90 % | 99.90 % | 0.03 % |

"Pass validation" is exact match under the case rule of each family. `securimage*` and `gregwar` are compared ignoring case, as those libraries' own checks do (`exact_match_ignoring_case` in the output of `omnicaptcha evaluate`); `dchest`, `lepture`, `kaptcha`, `svgcaptcha` and `chinese` are compared exactly (`exact_match`). Gregwar's check also accepts `1` for `l` and `0` for `o`; that equivalence is not applied here, so its figure is a lower bound on what its check would accept.

## Scope and limitations

The table reports recognition accuracy on images generated locally by each library. It supports a narrow statement: one architecture, trained with one set of hyperparameters, reads the output of these eight generator configurations at the rates shown. How far that extends is bounded by the following.

- **Same distribution.** Training, validation and test images come from the same generator in the same configuration and differ only in seed. Accuracy on a deployment that changes fonts, sizes, charsets or distortion settings is not measured.
- **Configurations.** `securimage`, `securimage-3.6.8`, `gregwar`, `dchest`, `kaptcha` and `svgcaptcha` use each library's default settings. The `captcha` library draws whatever text it is given, so `lepture` fixes one choice: four to six digits and upper-case letters at the default size and font. `chinese` uses base64Captcha's Chinese driver with explicit settings: 180×60, four characters, one hollow line and one sine line.
- **One run per family.** Each row is a single training run with a single seed. No variance across seeds is reported, so differences in the last decimals between rows should not be read as significant.
- **Recognition only.** The measurement is whether a model reads an image. Rate limiting, behavioural signals and the other measures a deployed system uses alongside a CAPTCHA are outside its scope, and no deployed system was tested.
- **Open-source generators, run locally.** Every image is produced by a library running in a local Docker container. The project does not collect images from third-party services.
- **No pretrained weights.** Trained checkpoints are not distributed. The results are reproduced with the commands under [Quick start](#quick-start).

That text CAPTCHAs can be read by machine-learning models has been established for some time; see Bursztein, Martin and Mitchell, [*Text-based CAPTCHA strengths and weaknesses*](https://doi.org/10.1145/2046707.2046724) (CCS 2011), and Ye et al., [*Yet Another Text Captcha Solver*](https://doi.org/10.1145/3243734.3243754) (CCS 2018). These results are consistent with that work and extend it to a set of widely used open-source libraries under one shared pipeline.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync

# 1. Generate labelled datasets (family, directory, count, seed, parallel workers)
./generators/generate.sh securimage data/securimage/train 120000 1000 8
./generators/generate.sh securimage data/securimage/val     5000 2000 2
./generators/generate.sh securimage data/securimage/test   10000 3000 2

# 2. Train
uv run omnicaptcha train --family securimage \
    --train data/securimage/train --val data/securimage/val \
    --out runs/securimage-ctc --epochs 12

# 3. Score on held-out images
uv run omnicaptcha evaluate runs/securimage-ctc/best.safetensors data/securimage/test

# 4. Read individual images
uv run omnicaptcha solve runs/securimage-ctc/best.safetensors path/to/image.png
```

Replace `securimage` with any other family to reproduce its row: the counts, seeds and training command are the same for all of them. Generation is deterministic for a given family, count, seed and worker count, with two exceptions: Gregwar and Kaptcha seed part of their rendering from a source that cannot be fixed (PHP's clock for Gregwar's scatter filter, Java's default RNG for Kaptcha's ripple and noise), so those two repeat their codes and layout but not every pixel. Library versions are pinned, but the Docker base images are referenced by tag, so an image rebuilt later may differ in its base layers. Training is seeded, though results can differ in the last decimals across hardware.

From Python:

```python
from omnicaptcha import CaptchaSolver

solver = CaptchaSolver.from_checkpoint("runs/securimage-ctc/best.safetensors")
prediction = solver.solve("path/to/image.png")
print(prediction.text, prediction.confidence)
```

## How it is organised

| Concept | Where | What it is |
|---|---|---|
| Family | `src/omnicaptcha/families.py` | One generator in one configuration: charset, image size, crop, code length. |
| Generator | `generators/<name>/` | A Docker image, with the library version pinned, that writes images and a `labels.csv`. |
| Architecture | `src/omnicaptcha/models/` | A `Recognizer`: a network together with its loss and decoding rule. |
| Checkpoint | `src/omnicaptcha/checkpoint.py` | A safetensors file holding weights, architecture, configuration and family. |
| Router | `src/omnicaptcha/router.py` | A classifier that identifies which family an image comes from, or reports it as unknown. |

Two architectures are included:

- **`multihead-cnn`**: four convolution blocks and one softmax head per character. It is the architecture of an earlier Securimage recognizer (see [Credits](#credits-and-license)), whose published checkpoint `scripts/convert_securimage_baseline.py` converts to this project's format. It only reads codes of a fixed length.
- **`ctc-transformer`**: a residual convolutional backbone that turns the image into a sequence of columns, a two-layer Transformer encoder over that sequence, and a CTC head. It reads codes of any length and images of any width.

Training uses AdamW with a one-cycle learning rate, gradient clipping, mixed precision on CUDA, and affine and noise augmentation computed on the training device. Checkpoints are safetensors, so loading a model never executes code.

### Adding a family

1. Add a generator under `generators/<name>/`: a Docker image that accepts `--count`, `--out` and `--seed` and writes images plus `labels.csv` (`filename,label`). It must be open source and run locally. Register its name in `generators/generate.sh`.
2. Describe it as a `CaptchaFamily` in `families.py` and add it to `FAMILIES`.
3. Put eight generated images in `tests/fixtures/<name>/`; the test suite then runs the whole pipeline on them.
4. Generate data, train with `--family <name>`, and add a row to the results.

None of the seven families added after Securimage 3.6.6 needed a change to the recognizer, the training loop or their hyperparameters, including the Chinese family, whose alphabet of 500 Han characters is far larger than any of the others: eight times the next largest (62) and fifty times the smallest (10).

## Identifying the family

> **Experimental.** The router is implemented and covered by the test suite, but it has not been trained and evaluated at the scale of the recognizers above, so no accuracy or rejection rate is reported for it yet.

Each recognizer reads one family, so using one means knowing which family an image belongs to. The router is the piece that answers that: a small convolutional classifier over the known families plus an `other` class, which takes an image and returns the family it comes from, or reports it as unknown. It resizes every image to one canonical grayscale frame, so families of different sizes go through the same network.

The `other` class is trained on synthetic negatives — noise, gradients, shapes and plain undistorted text, all seeded and reproducible — so the router has examples of what *not* to recognize. An image is called known only when the top class is a family and its probability clears a threshold; anything else is reported as unknown rather than forced into the nearest family.

```bash
# 1. Build the datasets: one directory per class, each a family's images,
#    plus an "other" directory of synthetic negatives.
mkdir -p data/router/train
ln -s "$PWD"/data/securimage/train data/router/train/securimage
ln -s "$PWD"/data/chinese/train    data/router/train/chinese     # ...and the rest
uv run omnicaptcha negatives data/router/train/other 120000 --seed 1000

# 2. Train the router (same layout for the validation set)
uv run omnicaptcha train-router --train data/router/train --val data/router/val \
    --out runs/router --epochs 15

# 3. Identify images, collecting the unknown ones for later study
uv run omnicaptcha detect runs/router/router.safetensors path/to/*.png \
    --collect data/novelties
```

`detect` prints one line per image with the family (or `unknown`) and the confidence. With `--collect`, every image the router does not recognize is copied into one directory alongside a `novelties.csv` recording its closest class and confidence. The collected images show which kinds of input the trained families do not cover.

From Python:

```python
from omnicaptcha import Router

router = Router.from_checkpoint("runs/router/router.safetensors")
detection = router.detect("path/to/image.png")
print(detection.family, detection.confidence, detection.known)
```

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run mypy
uv run pytest
```

The tests run on eight real generated images per family in `tests/fixtures`, so they need neither Docker nor a dataset.

## Credits and license

MIT, see [LICENSE](LICENSE).

- The `multihead-cnn` architecture, and the checkpoint that `scripts/convert_securimage_baseline.py` converts, come from [securimage_solver](https://github.com/sampritipanda/securimage_solver) by Sampriti Panda (MIT), which in turn builds on [captcha_recognize](https://github.com/PatrickLib/captcha_recognize) by Patrick Li (Apache-2.0).
- The generators install these libraries inside their Docker images; none is redistributed here: [Securimage](https://github.com/dapphp/securimage) by Drew Phillips (BSD 2-Clause), [Gregwar/Captcha](https://github.com/Gregwar/Captcha) by Grégoire Passault (MIT), [dchest/captcha](https://github.com/dchest/captcha) by Dmitry Chestnykh (MIT), [captcha](https://github.com/lepture/captcha) by Hsiaoming Yang (BSD 3-Clause), [Kaptcha](https://github.com/penggle/kaptcha), the Google Code kaptcha project as republished by penggle (Apache-2.0), [svg-captcha](https://github.com/steambap/svg-captcha) by Weilin Shi (MIT) and [base64Captcha](https://github.com/mojocn/base64Captcha) by Eric Zhou (Apache-2.0), whose Chinese driver ships the [WenQuanYi Micro Hei](http://wenq.org/wqy2/) font. The svg-captcha generator rasterises the library's SVG output with [resvg-js](https://github.com/yisibl/resvg-js) (MPL-2.0).
