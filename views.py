from datetime import datetime
import json
import os
import re

import requests
from dotenv import load_dotenv

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import render, redirect
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt

from .models import AQIPrediction, AirQualityReading, SensorStation
from .model import predict_aqi

load_dotenv(settings.BASE_DIR / ".env")

WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

# Major Indian cities. The actual weather/pollution values are always fetched
# live from OpenWeather after the user selects a city.
CITY_NAMES = [
    "Pune", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
    "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Nagpur", "Nashik",
    "Aurangabad", "Surat", "Indore", "Bhopal", "Patna", "Chandigarh",
    "Noida", "Gurugram", "Thane", "Visakhapatnam", "Kochi", "Mysuru"
]


def login_view(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")

        user = authenticate(request, username=username, password=password)

        if user is not None:
            login(request, user)
            return redirect("home")

        messages.error(request, "Invalid Username or Password.")

    return render(request, "login.html")


@login_required
def home(request):
    predictions = (
        AQIPrediction.objects
        .select_related("reading__station")
        .order_by("-id")[:10]
    )

    labels = []
    values = []

    for p in reversed(predictions):
        labels.append(str(p.reading.date_time.date()))
        values.append(round(float(p.predicted_aqi), 2))

    news = get_pollution_news()
    latest = predictions[0] if predictions else None

    return render(
        request,
        "home.html",
        {
            "predictions": predictions,
            "labels": labels,
            "values": values,
            "news": news,
            "latest": latest,
            "cities": CITY_NAMES,
        },
    )


def live_weather(request):
    """
    Returns LIVE weather + air-pollution values for the selected city.
    No temperature/humidity/pollutant value is manually entered by the user.
    """
    city = request.GET.get("city", "").strip()

    if not city:
        return JsonResponse(
            {"ok": False, "message": "Please select a city."},
            status=400,
        )

    if not WEATHER_API_KEY or WEATHER_API_KEY.startswith("your-"):
        return JsonResponse(
            {"ok": False, "message": "WEATHER_API_KEY is missing in .env."},
            status=500,
        )

    try:
        weather_response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={
                "q": city,
                "appid": WEATHER_API_KEY,
                "units": "metric",
            },
            timeout=10,
        )

        weather_data = weather_response.json()

        if weather_response.status_code != 200:
            return JsonResponse(
                {
                    "ok": False,
                    "message": weather_data.get(
                        "message",
                        "Unable to fetch live weather data.",
                    ),
                },
                status=weather_response.status_code,
            )

        lat = weather_data["coord"]["lat"]
        lon = weather_data["coord"]["lon"]

        pollution_response = requests.get(
            "https://api.openweathermap.org/data/2.5/air_pollution",
            params={
                "lat": lat,
                "lon": lon,
                "appid": WEATHER_API_KEY,
            },
            timeout=10,
        )

        pollution_data = pollution_response.json()

        if pollution_response.status_code != 200:
            return JsonResponse(
                {
                    "ok": False,
                    "message": pollution_data.get(
                        "message",
                        "Weather is available, but live air-pollution data could not be fetched.",
                    ),
                },
                status=pollution_response.status_code,
            )

        components = (
            pollution_data.get("list", [{}])[0].get("components", {})
        )

        current = weather_data.get("main", {})
        wind = weather_data.get("wind", {})
        weather_description = (
            weather_data.get("weather", [{}])[0].get("description", "")
        )

        return JsonResponse(
            {
                "ok": True,
                "city": weather_data.get("name", city),
                "country": weather_data.get("sys", {}).get("country", ""),
                "temperature": current.get("temp"),
                "feels_like": current.get("feels_like"),
                "humidity": current.get("humidity"),
                "pressure": current.get("pressure"),
                "wind_speed": wind.get("speed"),
                "description": weather_description.title(),
                "pm25": components.get("pm2_5"),
                "pm10": components.get("pm10"),
                "co": components.get("co"),
                "no2": components.get("no2"),
                "so2": components.get("so2"),
                "o3": components.get("o3"),
                "api_time": timezone.now().strftime("%d-%m-%Y %H:%M:%S"),
            }
        )

    except requests.RequestException:
        return JsonResponse(
            {
                "ok": False,
                "message": "Internet connection/API request failed. Please try again."
            },
            status=503,
        )
    except Exception as exc:
        return JsonResponse(
            {"ok": False, "message": f"Live data error: {exc}"},
            status=500,
        )



def compare_cities(request):
    """Fetch live conditions for two cities and calculate ML AQI predictions."""
    city1 = request.GET.get("city1", "").strip()
    city2 = request.GET.get("city2", "").strip()

    if not city1 or not city2:
        return JsonResponse({"ok": False, "message": "Please select two cities."}, status=400)
    if city1.lower() == city2.lower():
        return JsonResponse({"ok": False, "message": "Please select two different cities."}, status=400)
    if not WEATHER_API_KEY or WEATHER_API_KEY.startswith("your-"):
        return JsonResponse({"ok": False, "message": "WEATHER_API_KEY is missing in .env."}, status=500)

    def get_city(city):
        weather_response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": WEATHER_API_KEY, "units": "metric"},
            timeout=10,
        )
        weather_data = weather_response.json()
        if weather_response.status_code != 200:
            raise ValueError(weather_data.get("message", f"Unable to fetch weather for {city}."))

        lat = weather_data["coord"]["lat"]
        lon = weather_data["coord"]["lon"]
        pollution_response = requests.get(
            "https://api.openweathermap.org/data/2.5/air_pollution",
            params={"lat": lat, "lon": lon, "appid": WEATHER_API_KEY},
            timeout=10,
        )
        pollution_data = pollution_response.json()
        if pollution_response.status_code != 200:
            raise ValueError(pollution_data.get("message", f"Unable to fetch air pollution for {city}."))

        components = pollution_data.get("list", [{}])[0].get("components", {})
        current = weather_data.get("main", {})
        wind = weather_data.get("wind", {})
        temp, humidity = current.get("temp"), current.get("humidity")
        required = [
            components.get("pm2_5"), components.get("pm10"), components.get("co"),
            components.get("no2"), components.get("so2"), components.get("o3"),
            temp, humidity,
        ]
        if any(v is None for v in required):
            raise ValueError(f"Live pollutant/weather data is incomplete for {city}.")

        predicted, category = predict_aqi(
            components["pm2_5"], components["pm10"], components["co"],
            components["no2"], components["so2"], components["o3"], temp, humidity
        )
        return {
            "city": weather_data.get("name", city),
            "country": weather_data.get("sys", {}).get("country", ""),
            "aqi": round(predicted, 2),
            "category": category,
            "temperature": temp,
            "humidity": humidity,
            "pm25": components["pm2_5"],
            "pm10": components["pm10"],
            "no2": components["no2"],
            "o3": components["o3"],
            "wind_speed": wind.get("speed"),
        }

    try:
        return JsonResponse({"ok": True, "city1": get_city(city1), "city2": get_city(city2)})
    except requests.RequestException:
        return JsonResponse({"ok": False, "message": "Internet connection/API request failed. Please try again."}, status=503)
    except Exception as exc:
        return JsonResponse({"ok": False, "message": str(exc)}, status=500)

@login_required
def manual_input_view(request):
    if request.method == "POST":
        try:
            city = request.POST.get("city", "").strip()

            if not city:
                messages.error(request, "Please select a city.")
                return redirect("manual_input")

            # These values are filled by the LIVE OpenWeather API in the browser.
            # The server receives them and never invents temperature/humidity.
            date = request.POST.get("date") or timezone.localdate().isoformat()

            pm25 = float(request.POST["pm25"])
            pm10 = float(request.POST["pm10"])
            co = float(request.POST["co"])
            no2 = float(request.POST["no2"])
            so2 = float(request.POST["so2"])
            o3 = float(request.POST["o3"])
            temp = float(request.POST["temp"])
            hum = float(request.POST["hum"])

            station, _ = SensorStation.objects.get_or_create(
                name=f"{city} Live Station",
                defaults={"location": city},
            )
            if station.location != city:
                station.location = city
                station.save(update_fields=["location"])

            predicted_aqi, category = predict_aqi(
                pm25, pm10, co, no2, so2, o3, temp, hum
            )

            # Date + current time. This avoids the old DateField/DateTimeField issue.
            selected_date = datetime.strptime(date, "%Y-%m-%d").date()
            date_time = datetime.combine(
                selected_date,
                timezone.localtime().time().replace(microsecond=0),
            )
            if settings.USE_TZ:
                from django.utils.timezone import make_aware
                date_time = make_aware(date_time)

            reading = AirQualityReading.objects.create(
                station=station,
                pm25=pm25,
                pm10=pm10,
                co=co,
                no2=no2,
                so2=so2,
                o3=o3,
                temperature=temp,
                humidity=hum,
                date_time=date_time,
            )

            AQIPrediction.objects.create(
                reading=reading,
                predicted_aqi=round(float(predicted_aqi), 2),
                aqi_category=category,
                model_used="Random Forest",
            )

            # SMS is optional. A Twilio problem must not break AQI prediction.
            sms_status = ""
            mobile = request.POST.get("mobile", "").strip()
            if mobile:
                try:
                    send_sms_message(
                        mobile,
                        f"AQI for {city}: {predicted_aqi:.2f}. Air Quality: {category}",
                    )
                    sms_status = "SMS sent successfully."
                except Exception as exc:
                    sms_status = f"Prediction saved. SMS was not sent: {exc}"

            return render(
                request,
                "result.html",
                {
                    "aqi": round(float(predicted_aqi), 2),
                    "category": category,
                    "date": date,
                    "city": city,
                    "temperature": temp,
                    "humidity": hum,
                    "pm25": pm25,
                    "pm10": pm10,
                    "co": co,
                    "no2": no2,
                    "so2": so2,
                    "o3": o3,
                    "sms_status": sms_status,
                },
            )

        except ValueError:
            messages.error(request, "Please enter valid numeric/live values.")
        except KeyError as exc:
            messages.error(request, f"Missing value: {exc}")
        except Exception as exc:
            messages.error(request, f"Prediction error: {exc}")

        return redirect("manual_input")

    return render(
        request,
        "manual_input_form.html",
        {
            "cities": CITY_NAMES,
            "today": timezone.localdate().isoformat(),
        },
    )


def search_aqi(request):
    station_id = request.GET.get("station")
    date = request.GET.get("date")
    results = None
    stations = SensorStation.objects.all()

    if station_id and date:
        try:
            parsed_date = datetime.strptime(date, "%Y-%m-%d").date()
            results = (
                AirQualityReading.objects
                .filter(
                    station__id=station_id,
                    date_time__date=parsed_date,
                )
                .select_related("station")
            )
        except ValueError:
            results = None

    return render(
        request,
        "search_aqi.html",
        {"results": results, "stations": stations},
    )


# ================= CHATBOT =================

@csrf_exempt
def chatbot(request):
    if request.method != "POST":
        return JsonResponse({"reply": "POST request required."})

    try:
        data = json.loads(request.body)
        user_message = data.get("message", "").strip()

        if not user_message:
            return JsonResponse({"reply": "Please enter a message."})

        text = user_message.lower()

        # Live weather question from chatbot.
        weather_keywords = [
            "weather", "temperature", "rain", "raining",
            "forecast", "humidity", "climate"
        ]

        if any(word in text for word in weather_keywords):
            city = "Pune"

            match = re.search(
                r"(?:weather|temperature|humidity|rain|forecast|climate)\s+(?:in|of|at)?\s*([a-zA-Z ]+)",
                user_message,
                re.IGNORECASE,
            )
            if match:
                possible_city = match.group(1).strip()
                if possible_city:
                    city = possible_city

            result = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={
                    "q": city,
                    "appid": WEATHER_API_KEY,
                    "units": "metric",
                },
                timeout=10,
            )
            weather = result.json()

            if result.status_code == 200:
                reply = (
                    f"🌍 City: {weather['name']}\n"
                    f"🌡 Temperature: {weather['main']['temp']}°C\n"
                    f"💧 Humidity: {weather['main']['humidity']}%\n"
                    f"🌬 Wind: {weather['wind']['speed']} m/s\n"
                    f"☁ Weather: {weather['weather'][0]['description'].title()}"
                )
            else:
                reply = weather.get("message", "City not found.")

        else:
            # Keep chatbot optional. If OpenAI is not configured, return a useful reply.
            openai_key = os.getenv("OPENAI_API_KEY", "")
            if not openai_key or openai_key.startswith("sk-your"):
                reply = (
                    "I can help with AQI, pollution, temperature, humidity "
                    "and weather. Try: 'weather in Pune'."
                )
            else:
                from openai import OpenAI
                ai = OpenAI(api_key=openai_key)
                response = ai.chat.completions.create(
                    model="gpt-4.1-mini",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an AI assistant for an Air Quality "
                                "Prediction System. Answer only AQI, pollution, "
                                "weather and environment questions. Keep answers short."
                            ),
                        },
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=300,
                )
                reply = response.choices[0].message.content

        return JsonResponse({"reply": reply})

    except Exception as exc:
        return JsonResponse({"reply": f"Chatbot error: {exc}"})


# ================= SMS =================

def send_sms_message(mobile, message):
    from twilio.rest import Client

    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_PHONE_NUMBER")

    if not account_sid or not auth_token or not from_number:
        raise ValueError("Twilio settings are missing in .env.")

    mobile = mobile.strip()
    if not mobile.startswith("+"):
        mobile = "+91" + mobile

    client = Client(account_sid, auth_token)

    sms = client.messages.create(
        body=message,
        from_=from_number,
        to=mobile,
    )
    return sms.sid


@csrf_exempt
def send_sms(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST request required"}, status=405)

    try:
        mobile = request.POST.get("mobile", "").strip()
        message = request.POST.get("message", "").strip()

        sid = send_sms_message(mobile, message)

        return JsonResponse({"status": "SMS sent", "sid": sid})
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)


# ================= LIVE NEWS =================

def get_pollution_news():
    if not NEWS_API_KEY:
        return []

    try:
        response = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": "air pollution OR air quality OR pollution OR climate change",
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": 8,
                "apiKey": NEWS_API_KEY,
            },
            timeout=10,
        )

        data = response.json()
        news_list = []

        if data.get("status") == "ok":
            for article in data.get("articles", []):
                title = article.get("title") or ""
                if title and title != "[Removed]":
                    news_list.append(
                        {
                            "title": title,
                            "url": article.get("url", "#"),
                        }
                    )

        return news_list[:8]

    except Exception:
        return []
