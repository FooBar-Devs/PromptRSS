FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py generate_topics.py main.py rss_processor.py ./

CMD ["python", "main.py"]
