// Generates labelled svg-captcha images with the library's defaults: four
// characters on a 150x50 image, drawn as vector glyphs and then rasterised.
//
// Usage: node generate.js --count=1000 --out=/data [--seed=42]
//
// Each image is written as "<index>_<code>.png" and listed in "labels.csv"
// (columns: filename,label) inside the output directory.
'use strict';

const fs = require('fs');
const path = require('path');
const svgCaptcha = require('svg-captcha');
const { Resvg } = require('@resvg/resvg-js');

// A small seeded PRNG. svg-captcha takes all of its randomness (text, per-glyph
// rotation and the noise lines) from Math.random, so replacing it with a seeded
// generator fixes the SVG. The glyphs are emitted as explicit paths, so the
// SVG and the raster are fully reproducible.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function option(name, fallback) {
  const hit = process.argv.find((arg) => arg.startsWith(`--${name}=`));
  return hit === undefined ? fallback : hit.slice(name.length + 3);
}

const count = parseInt(option('count', '0'), 10);
const out = option('out', '');
const seed = parseInt(option('seed', '0'), 10);

if (!(count >= 1) || out === '') {
  process.stderr.write('usage: generate --count=N --out=DIR [--seed=N]\n');
  process.exit(2);
}

Math.random = mulberry32(seed);

fs.mkdirSync(out, { recursive: true });

let csv = 'filename,label\n';
for (let i = 0; i < count; i++) {
  // No `background` is passed to svg-captcha on purpose: it would force
  // multi-colour glyphs. The default (color: false) draws dark grey text on a
  // transparent canvas, and the white background is painted by the rasteriser.
  const { text, data } = svgCaptcha.create();
  const png = new Resvg(data, { background: '#ffffff' }).render().asPng();
  const filename = `${String(i).padStart(7, '0')}_${text}.png`;
  fs.writeFileSync(path.join(out, filename), png);
  csv += `${filename},${text}\n`;
}
fs.writeFileSync(path.join(out, 'labels.csv'), csv);
