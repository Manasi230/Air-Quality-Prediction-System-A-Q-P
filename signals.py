from django.db.models.signals import post_save
from django.dispatch import receiver
from .models import AirQualityReading, AQIPrediction
from .views import predict_aqi

@receiver(post_save, sender=AirQualityReading)
def make_prediction(sender, instance, **kwargs):
    aqi, category = predict_aqi(
        instance.pm25, instance.pm10, instance.co,
        instance.no2, instance.so2, instance.o3,
        instance.temperature, instance.humidity
    )
    AQIPrediction.objects.create(
        reading=instance,
        predicted_aqi=aqi,
        aqi_category=category,
        model_used="RandomForest"
    )
