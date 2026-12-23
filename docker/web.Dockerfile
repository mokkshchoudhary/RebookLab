FROM node:24-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202 AS build
WORKDIR /app
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci
COPY apps/web/ ./
# Next.js writes the address of the API into the build, so it cannot be changed when the container starts.
ARG REBOOKLAB_API_URL=http://api:8200
RUN REBOOKLAB_API_URL=$REBOOKLAB_API_URL npm run build

FROM node:24-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202 AS runtime
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1
WORKDIR /app
RUN groupadd --gid 10001 web && useradd --uid 10001 --gid 10001 --no-create-home web
COPY --from=build --chown=10001:10001 /app/package.json /app/package-lock.json ./
RUN npm ci --omit=dev
COPY --from=build --chown=10001:10001 /app/.next ./.next
USER 10001:10001
EXPOSE 3200
CMD ["node_modules/.bin/next", "start", "-H", "0.0.0.0", "-p", "3200"]
