FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive

# can-utils provides canplayer; iproute2 and kmod let the container create vcan0 by itself
RUN apt-get update && apt-get install -y --no-install-recommends \
    can-utils \
    iproute2 \
    kmod \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY docker/can-player/entrypoint.sh /usr/local/bin/entrypoint.sh
# Strips CRLF in case the repository was checked out on Windows
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
