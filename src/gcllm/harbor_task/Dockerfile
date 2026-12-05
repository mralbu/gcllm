# The repository as it was just before the commit, with the change staged, in /app.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# The verifier shares this container, so its grader is installed here.
RUN pip install --no-cache-dir 'harbor-rewardkit==0.2.*'

COPY fixture /opt/gcllm/fixture
RUN git config --system --add safe.directory /app \
    && sh /opt/gcllm/fixture/setup.sh /app

WORKDIR /app
