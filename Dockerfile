# Two images from one file:  app = API, first download and scheduled update;  dashboard = Streamlit page.
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src HOME=/tmp
WORKDIR /app
COPY requirements.lock ./

FROM base AS app
COPY deploy/requirements-app.txt deploy/
RUN pip install -r deploy/requirements-app.txt -c requirements.lock
COPY config config
COPY trained_models trained_models
COPY src src
# the quality reports of an update; writable for any user id, because the container runs as the owner of dataset/
RUN mkdir -p dataset reports/data_quality reports/figures && chmod -R 777 reports
USER 1000:1000
ENTRYPOINT ["python", "-m", "accident_risk"]
CMD ["serve", "--host", "0.0.0.0"]

FROM base AS dashboard
COPY deploy/requirements-dashboard.txt deploy/
RUN pip install -r deploy/requirements-dashboard.txt -c requirements.lock
COPY config config
COPY src src
USER 1000:1000
ENTRYPOINT ["python", "-m", "accident_risk"]
CMD ["dashboard", "--host", "0.0.0.0"]
