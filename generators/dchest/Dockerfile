# Reproducible dchest/captcha image generator.
FROM golang:1.23-alpine AS build
ARG DCHEST_VERSION=v1.1.0
WORKDIR /src
COPY main.go .
RUN go mod init omnicaptcha/generators/dchest \
    && go get "github.com/dchest/captcha@${DCHEST_VERSION}" \
    && CGO_ENABLED=0 go build -o /generate .

FROM scratch
COPY --from=build /generate /generate
ENTRYPOINT ["/generate"]
