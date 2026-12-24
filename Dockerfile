FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN useradd --create-home app && mkdir /models && chown app /models
USER app
ENV CR_MODEL_CACHE=/models

EXPOSE 8000
CMD ["uvicorn", "contract_review.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
