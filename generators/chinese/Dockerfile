# Reproducible base64Captcha (Chinese driver) image generator.
FROM golang:1.23-alpine AS build
ARG BASE64CAPTCHA_VERSION=v1.3.8
WORKDIR /src
COPY main.go .
RUN go mod init omnicaptcha/generators/chinese \
    && go get "github.com/mojocn/base64Captcha@${BASE64CAPTCHA_VERSION}" \
    && CGO_ENABLED=0 go build -o /generate .

FROM scratch
COPY --from=build /generate /generate
ENTRYPOINT ["/generate"]
