FROM python:3.9-slim

WORKDIR /app

COPY v7b.py .

RUN pip install yfinance pandas numpy matplotlib python-binance

CMD ["python", "-u", "v7b.py"]
