# 1. Use official lightweight Python image matching your environment
FROM python:3.12-slim

# 2. Prevent Python from writing .pyc files & enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. Set working directory inside the container
WORKDIR /app

# 4. Copy requirements first (leverages Docker layer caching for fast rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 5. Copy your application code, shared preprocessing module, tests & trained pipeline
COPY src/ ./src/
COPY models/ ./models/
COPY tests/ ./tests/
COPY app.py .

# 6. Expose Streamlit's default port
EXPOSE 8501

# 7. Healthcheck to ensure Streamlit server stays responsive
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# 8. Launch the Streamlit app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
