FROM brotato-cuda-harbor-base:latest

COPY --chown=agent:agent start/ocean /app/ocean
COPY --chown=agent:agent start/config /app/config
COPY dev /app/dev
RUN set -eux; \
    nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v \
        -I/app/dev/shim -I/app/ocean/brotato_fast -I/app/ocean/brotato \
        /app/dev/dev_harness.cu -o /app/dev/dev_baseline -lcublas -lcublasLt 2>/dev/null; \
    rm -rf /opt/brotato-ref; \
    chmod -R a+rX /app; \
    chmod -R u+w /app/ocean/brotato_fast /app/config; \
    find /app/ocean -type f -exec chmod 0644 {} +; \
    find /app/config -type f -exec chmod 0644 {} +; \
    chmod -R a-w /app/dev; \
    chmod 0555 /app/dev /app/dev/run_dev_bench.sh /app/dev/dev_baseline; \
    find /app/dev -type f -exec chmod a+r {} +
WORKDIR /app
USER agent
