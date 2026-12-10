FROM python:3.11-slim
WORKDIR /loom
COPY src src
COPY examples examples
COPY tests tests
ENV PYTHONPATH=/loom/src PYTHONDONTWRITEBYTECODE=1
CMD ["python3", "-m", "tokenloom", "--root", "/state", "serve", "--host", "0.0.0.0"]
