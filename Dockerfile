# syntax=docker/dockerfile:1

ARG RUST_VERSION=1.92.0

FROM rust:${RUST_VERSION}-slim-bookworm AS builder

WORKDIR /workspace

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release -p ferrum-server

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /home/ferrum ferrum \
    && mkdir -p /models /app \
    && chown -R ferrum:ferrum /models /app

COPY --from=builder /workspace/target/release/ferrum-server /usr/local/bin/ferrum-server

USER ferrum
WORKDIR /app

ENV FERRUM_HOST=0.0.0.0
ENV FERRUM_PORT=5253

EXPOSE 5253

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${FERRUM_PORT}/ready" >/dev/null || exit 1

ENTRYPOINT ["ferrum-server"]
