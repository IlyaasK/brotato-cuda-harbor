FROM brotato-cuda-harbor-base:latest

RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema \
    && rm -rf /var/lib/apt/lists/*

COPY --chown=agent:agent start/src /app/src
COPY dev /app/dev
RUN set -eux; \
    nvcc -O3 -std=c++17 -arch=sm_120 \
        -I/app/dev/shim -c /app/dev/dev_harness_main.cu \
        -o /app/dev/dev_harness_main.o; \
    nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v \
        -Xcompiler -ffunction-sections,-fdata-sections \
        -I/app/src -I/app/dev/shim -c /app/dev/shim/cand_adapter.cu \
        -o /tmp/dev_base_cand.o 2>/dev/null; \
    nvcc -arch=sm_120 /app/dev/dev_harness_main.o /tmp/dev_base_cand.o \
        -Xlinker --gc-sections \
        -o /app/dev/dev_baseline -lcublas -lcublasLt 2>/dev/null; \
    rm -f /tmp/dev_base_cand.o; \
    rm -rf /opt/brotato-ref /tests; \
    chmod -R a+rX /app; \
    chmod -R u+w /app/src; \
    find /app/src -type f -exec chmod 0644 {} +; \
    chmod -R a-w /app/dev; \
    chmod 0555 /app/dev /app/dev/run_dev_bench.sh /app/dev/dev_baseline; \
    find /app/dev -type f -exec chmod a+r {} +; \
    su -s /bin/bash agent -c 'cd /app && git init -q && git config user.email "dev@local" && git config user.name "dev" && printf "build/\n*.o\n" > /app/.gitignore && git add .gitignore src && git commit -qm "baseline"'
WORKDIR /app
USER agent
