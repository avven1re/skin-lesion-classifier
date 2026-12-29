FROM python:3.14.2-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /code

ENV PATH="/code/.venv/bin:$PATH"

COPY pyproject.toml uv.lock .python-version README.md ./
COPY ./src ./src/

RUN uv sync --locked --no-dev --group api

COPY ./models/skinlesion_final_model.onnx ./models/

EXPOSE 9696

ENTRYPOINT ["uvicorn", "skinlesion.predict:app", "--host", "0.0.0.0", "--port", "9696"]