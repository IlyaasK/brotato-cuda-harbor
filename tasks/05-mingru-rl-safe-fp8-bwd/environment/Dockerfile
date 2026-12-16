FROM brotato-cuda-harbor-base:latest

COPY --chown=agent:agent start/src /app/src
COPY dev /app/dev
RUN set -eux; \
    nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v \
        -Xcompiler -ffunction-sections,-fdata-sections \
        -I/app/src -I/app/dev/shim -c /app/dev/dev_harness_fp8.cu \
        -o /tmp/dev_baseline.o 2>/dev/null; \
    nvcc -arch=sm_120 /tmp/dev_baseline.o -Xlinker --gc-sections \
        -o /app/dev/dev_baseline -lcublas -lcublasLt 2>/dev/null; \
    rm -f /tmp/dev_baseline.o; \
    rm -rf /opt/brotato-ref; \
    chmod -R a+rX /app; \
    chmod -R u+w /app/src; \
    find /app/src -type f -exec chmod 0644 {} +; \
    chmod -R a-w /app/dev; \
    chmod 0555 /app/dev /app/dev/run_dev_bench.sh /app/dev/dev_baseline; \
    find /app/dev -type f -exec chmod a+r {} +
WORKDIR /app
USER agent
