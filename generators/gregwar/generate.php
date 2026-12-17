<?php

/**
 * Generates labelled Gregwar/Captcha images with the library's defaults.
 *
 * Usage: php generate.php --count=1000 --out=/data [--seed=42]
 *
 * Each image is written as "<index>_<code>.png" and listed in "labels.csv"
 * (columns: filename,label) inside the output directory.
 */

declare(strict_types=1);

require __DIR__ . '/vendor/autoload.php';

use Gregwar\Captcha\CaptchaBuilder;
use Gregwar\Captcha\PhraseBuilder;

$options = getopt('', ['count:', 'out:', 'seed::']);
$count = (int) ($options['count'] ?? 0);
$outDir = $options['out'] ?? '';

if ($count < 1 || $outDir === '') {
    fwrite(STDERR, "Usage: php generate.php --count=N --out=DIR [--seed=N]\n");
    exit(2);
}

// The library draws the image with mt_rand() but picks the phrase with
// random_int(), which cannot be seeded. The phrase is drawn here instead, from
// the library's own default charset and length.
$defaults = new PhraseBuilder();
$charset = $defaults->charset;
$length = $defaults->length;

if (isset($options['seed'])) {
    mt_srand((int) $options['seed']);
}

if (!is_dir($outDir) && !mkdir($outDir, 0755, true)) {
    fwrite(STDERR, "Cannot create output directory: {$outDir}\n");
    exit(1);
}

$labels = fopen($outDir . '/labels.csv', 'w');
fputcsv($labels, ['filename', 'label'], ',', '"', '');

for ($i = 0; $i < $count; $i++) {
    $code = '';
    for ($j = 0; $j < $length; $j++) {
        $code .= $charset[mt_rand(0, strlen($charset) - 1)];
    }

    $builder = new CaptchaBuilder($code);
    $builder->build();

    $filename = sprintf('%07d_%s.png', $i, $code);

    // The library saves JPEG; PNG keeps the dataset free of compression noise.
    imagepng($builder->getGd(), $outDir . '/' . $filename);
    fputcsv($labels, [$filename, $code], ',', '"', '');
}

fclose($labels);
