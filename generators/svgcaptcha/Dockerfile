# Reproducible svg-captcha image generator.
FROM node:20-alpine
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY generate.js .
ENTRYPOINT ["node", "generate.js"]
