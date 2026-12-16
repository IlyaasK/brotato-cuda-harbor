FROM brotato-cuda-harbor-base:latest

COPY --chown=agent:agent start/ocean /app/ocean
COPY --chown=agent:agent start/config /app/config
RUN chmod -R a+rX /app \
    && chmod -R u+w /app/ocean/brotato_fast /app/config \
    && find /app/ocean -type f -exec chmod 0644 {} + \
    && find /app/config -type f -exec chmod 0644 {} +
WORKDIR /app
USER agent
