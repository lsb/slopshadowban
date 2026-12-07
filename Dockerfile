# The server as a container image (fly.io, or `container`/Docker locally).
#
# Stage 1 builds the server binary. The final stage holds only that binary and the three
# model files it reads: no toolchain, sources or Cargo.lock.
FROM rust:1-bookworm AS build
# On x86_64, let the compiler use AVX2/FMA in the portable loops too (the hand-written
# kernels in src/linear.rs check for AVX2 at run time either way).
ENV CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=x86-64-v3"
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY .cargo .cargo
COPY src src
COPY assets assets
COPY web web
COPY models/KLM-1.6-Chat models/KLM-1.6-Chat
RUN cargo build --release --bin server && cp target/release/server /server

# Benchmark image (`--build-target bench`, not deployed): kernel tests and decode speed on the
# machine it runs on. See scripts/flybench.sh.
FROM build AS bench
COPY RESEARCH_LOG.md ./
RUN cargo build --release --bin generate && cargo test --release --lib --no-run
COPY scripts/flybench.sh /flybench.sh
CMD ["/flybench.sh"]

FROM debian:bookworm-slim
WORKDIR /app
COPY --from=build /server /app/server
COPY models/KLM-1.6-Chat/config.json models/KLM-1.6-Chat/tokenizer.json models/KLM-1.6-Chat/model.i8b128.safetensors models/KLM-1.6-Chat/
EXPOSE 8080
CMD ["/app/server", "--listen", "0.0.0.0:8080", "--threads", "4", "--max-concurrent", "4"]
