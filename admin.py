from django.contrib import admin

from .models import SensorStation, AirQualityReading, AQIPrediction
admin.site.register(SensorStation)
admin.site.register(AirQualityReading)
admin.site.register(AQIPrediction)
