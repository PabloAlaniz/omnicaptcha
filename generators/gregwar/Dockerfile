# Reproducible Gregwar/Captcha image generator.
FROM composer:2 AS deps
ARG GREGWAR_VERSION=v2.1.1
WORKDIR /app
RUN composer require --no-interaction --no-progress --ignore-platform-reqs \
        "gregwar/captcha:${GREGWAR_VERSION}"

FROM php:8.3-cli-alpine
RUN apk add --no-cache freetype libpng \
    && apk add --no-cache --virtual .build-deps freetype-dev libpng-dev \
    && docker-php-ext-configure gd --with-freetype \
    && docker-php-ext-install -j"$(nproc)" gd \
    && apk del .build-deps
WORKDIR /app
COPY --from=deps /app/vendor vendor
COPY generate.php .
ENTRYPOINT ["php", "generate.php"]
