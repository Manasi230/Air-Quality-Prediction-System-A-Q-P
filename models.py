from django.db import models

class SensorStation(models.Model):
    name = models.CharField(max_length=100)
    location = models.CharField(max_length=100)
    def __str__(self):
        return f"{self.name} - {self.location}"

class AirQualityReading(models.Model):
    station = models.ForeignKey(SensorStation, on_delete=models.CASCADE)
    pm25 = models.FloatField()
    pm10 = models.FloatField()
    co = models.FloatField()
    no2 = models.FloatField()
    so2 = models.FloatField()
    o3 = models.FloatField()
    temperature = models.FloatField()
    humidity = models.FloatField()
    date_time = models.DateTimeField()

    def __str__(self):
        return f"{self.station.name} - {self.date_time.strftime('%Y-%m-%d %H:%M')}"

class AQIPrediction(models.Model):
    reading = models.ForeignKey(AirQualityReading, on_delete=models.CASCADE)
    predicted_aqi = models.FloatField()
    aqi_category = models.CharField(max_length=50)
    model_used = models.CharField(max_length=50, default='Random Forest')

    def __str__(self):
        return f"{self.reading} - {self.aqi_category}"
