FROM brotato-cuda-harbor-base:latest

COPY --chown=agent:agent start/src /app/src
RUN chmod -R a+rX /app \
    && chmod -R u+w /app/src \
    && find /app/src -type f -exec chmod 0644 {} +
WORKDIR /app
USER agent
