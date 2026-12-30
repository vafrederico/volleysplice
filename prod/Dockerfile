FROM node:24-alpine@sha256:d32cdf619f63fe0471182d08996dd516c6275bb5fd31ae06e55a570bd9e1ad43 AS build

WORKDIR /app/prod
COPY prod/package.json prod/package-lock.json ./
RUN npm ci
COPY . /app/
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.31.2-alpine@sha256:6320020c7da8714feab524e02c08c5a1958675c4e68700e93a2fd8970b065786

USER root
RUN apk upgrade --no-cache

COPY --chown=101:101 prod/nginx.conf /etc/nginx/conf.d/default.conf
COPY --chown=101:101 --from=build /app/prod/dist /usr/share/nginx/html

USER 101:101

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1:8080/ || exit 1
