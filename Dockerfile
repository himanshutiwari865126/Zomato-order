FROM python:3.12-slim
WORKDIR /app
ENV PYTHONPATH=/app
# requirements first, so the dependency layer is cached between code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python scripts/partD_build_index.py
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
