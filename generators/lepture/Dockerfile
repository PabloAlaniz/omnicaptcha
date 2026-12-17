# Reproducible generator for the "captcha" Python library (lepture/captcha).
FROM python:3.12-slim
ARG CAPTCHA_VERSION=0.7.1
ARG PILLOW_VERSION=11.3.0
RUN pip install --no-cache-dir "captcha==${CAPTCHA_VERSION}" "pillow==${PILLOW_VERSION}"
WORKDIR /app
COPY generate.py .
ENTRYPOINT ["python", "generate.py"]
