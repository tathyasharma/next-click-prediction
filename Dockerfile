# Serving image: ONNX Runtime only, no PyTorch.
FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY artifacts/model.onnx artifacts/serving_meta.npz ./artifacts/
USER nobody
EXPOSE 8000
CMD ["uvicorn", "nextclick.serve:app", "--host", "0.0.0.0", "--port", "8000"]
