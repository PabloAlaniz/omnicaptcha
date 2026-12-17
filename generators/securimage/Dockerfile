# Reproducible Securimage image generator.
#
# Securimage 3.6.6 (the version the 2018 baseline was trained on) does not
# parse on PHP 8, so the generator is pinned to PHP 7.4.
ARG PHP_VERSION=7.4

FROM composer:2 AS deps
ARG SECURIMAGE_VERSION=3.6.6
WORKDIR /app
RUN composer require --no-interaction --no-progress --ignore-platform-reqs \
        "dapphp/securimage:${SECURIMAGE_VERSION}"

FROM php:${PHP_VERSION}-cli-alpine
RUN apk add --no-cache freetype libpng \
    && apk add --no-cache --virtual .build-deps freetype-dev libpng-dev \
    && docker-php-ext-configure gd --with-freetype \
    && docker-php-ext-install -j"$(nproc)" gd \
    && apk del .build-deps
WORKDIR /app
COPY --from=deps /app/vendor vendor
COPY generate.php .
ENTRYPOINT ["php", "generate.php"]
