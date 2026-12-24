# Container for the Hotel Booking Cancellation Prediction app (Task 04)
#   docker build -t hotel-cancel .
#   docker run -p 8501:8501 hotel-cancel        -> http://localhost:8501
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY results/ results/
COPY dataset/hotel_bookings_cleaned.csv.gz dataset/
COPY .streamlit/ .streamlit/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
