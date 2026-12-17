import com.google.code.kaptcha.impl.DefaultKaptcha;
import com.google.code.kaptcha.util.Config;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;
import java.util.Random;

/**
 * Generates labelled Kaptcha (penggle/kaptcha) images with the library's
 * defaults: five characters on a 200x50 image.
 *
 * <p>Usage: java -jar generate.jar --count=1000 --out=/data [--seed=42]
 *
 * <p>Each image is written as "&lt;index&gt;_&lt;code&gt;.png" and listed in
 * "labels.csv" (columns: filename,label) inside the output directory.
 */
public final class Main {
    // Kaptcha's default kaptcha.textproducer.char.string and .char.length.
    private static final String CHARSET = "abcde2345678gfynmnpwx";
    private static final int LENGTH = 5;

    private Main() {
    }

    public static void main(String[] args) throws IOException {
        int count = -1;
        String out = null;
        long seed = 0;
        for (String arg : args) {
            if (arg.startsWith("--count=")) {
                count = Integer.parseInt(arg.substring("--count=".length()));
            } else if (arg.startsWith("--out=")) {
                out = arg.substring("--out=".length());
            } else if (arg.startsWith("--seed=")) {
                seed = Long.parseLong(arg.substring("--seed=".length()));
            }
        }
        if (count < 1 || out == null) {
            System.err.println("usage: generate --count=N --out=DIR [--seed=N]");
            System.exit(2);
        }

        DefaultKaptcha kaptcha = new DefaultKaptcha();
        kaptcha.setConfig(new Config(new Properties()));

        // The library picks its text from the operating system's RNG, which a
        // dataset cannot reproduce. The text is drawn here instead, from the
        // library's own default charset and length, so a seed fixes the codes.
        Random rng = new Random(seed);

        Path dir = Path.of(out);
        Files.createDirectories(dir);
        try (BufferedWriter labels =
                Files.newBufferedWriter(dir.resolve("labels.csv"), StandardCharsets.UTF_8)) {
            labels.write("filename,label\n");
            for (int i = 0; i < count; i++) {
                StringBuilder builder = new StringBuilder(LENGTH);
                for (int j = 0; j < LENGTH; j++) {
                    builder.append(CHARSET.charAt(rng.nextInt(CHARSET.length())));
                }
                String code = builder.toString();
                String filename = String.format("%07d_%s.png", i, code);
                BufferedImage image = kaptcha.createImage(code);
                ImageIO.write(image, "png", new File(dir.toFile(), filename));
                labels.write(filename + "," + code + "\n");
            }
        }
    }
}
