# Reproducible Kaptcha (penggle/kaptcha) image generator.
FROM maven:3.9-eclipse-temurin-21 AS build
ARG KAPTCHA_VERSION=2.3.2
WORKDIR /app
COPY pom.xml .
COPY src ./src
RUN mvn -q -B -Dkaptcha.version="${KAPTCHA_VERSION}" package

FROM eclipse-temurin:21-jre
# Kaptcha renders text with AWT, which needs fontconfig and a font on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends fontconfig fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /app/target/generate.jar /generate.jar
ENTRYPOINT ["java", "-Djava.awt.headless=true", "-jar", "/generate.jar"]
