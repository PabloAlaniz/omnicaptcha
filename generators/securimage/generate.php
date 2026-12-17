<?php

/**
 * Generates labelled Securimage CAPTCHA images.
 *
 * Usage: php generate.php --count=1000 --out=/data [--seed=42]
 *
 * Each image is written as "<index>_<code>.png" and listed in "labels.csv"
 * (columns: filename,label) inside the output directory.
 */

declare(strict_types=1);

// Securimage 3.6.6 predates PHP 8 and triggers float-to-int deprecations.
error_reporting(E_ALL & ~E_DEPRECATED);

require __DIR__ . '/vendor/autoload.php';

/**
 * Securimage renders straight to the HTTP response. This subclass keeps the
 * rendered image in memory so it can be saved to disk together with its code.
 */
final class OfflineSecurimage extends Securimage
{
    /** Skips the HTTP output step of the parent class. */
    protected function output()
    {
    }

    /** @return array{0: string, 1: \GdImage} the displayed code and the image */
    public function render(): array
    {
        $this->doImage();

        return [$this->code_display, $this->im];
    }
}

$options = getopt('', ['count:', 'out:', 'seed::']);
$count = (int) ($options['count'] ?? 0);
$outDir = $options['out'] ?? '';

if ($count < 1 || $outDir === '') {
    fwrite(STDERR, "Usage: php generate.php --count=N --out=DIR [--seed=N]\n");
    exit(2);
}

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
    $captcha = new OfflineSecurimage([
        'no_session' => true,
        'no_exit' => true,
        'send_headers' => false,
        'use_database' => false,
    ]);

    [$code, $image] = $captcha->render();
    $filename = sprintf('%07d_%s.png', $i, $code);

    imagepng($image, $outDir . '/' . $filename);
    fputcsv($labels, [$filename, $code], ',', '"', '');

    if (($i + 1) % 1000 === 0) {
        fwrite(STDERR, sprintf("%d/%d\n", $i + 1, $count));
    }
}

fclose($labels);
