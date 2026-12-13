FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py class_names.txt agri_vision_model.h5 ./
COPY templates ./templates

EXPOSE 5000

CMD ["python", "app.py"]
