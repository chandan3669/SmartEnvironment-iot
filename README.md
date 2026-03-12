# 🌍 SmartEnvironment-IoT

<p align="center">

![ESP32](https://img.shields.io/badge/Platform-ESP32-blue?style=for-the-badge)
![IoT](https://img.shields.io/badge/Technology-IoT-green?style=for-the-badge)
![Arduino](https://img.shields.io/badge/Framework-Arduino-orange?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)

</p>

---

## 🚀 Project Overview

**SmartEnvironment-IoT** is an intelligent **IoT-based environmental monitoring system** built using **ESP32** and multiple sensors.

The system continuously monitors environmental conditions such as:

- 🌡 Temperature  
- 💧 Humidity  
- 🔥 Flame detection  
- ☁ Gas / Smoke levels  

The system analyzes sensor readings and can trigger alerts when abnormal environmental conditions are detected.

This project is ideal for:

- Smart Home Monitoring
- Industrial Safety Systems
- Environmental Monitoring
- IoT Learning Projects
- Engineering Expo Demonstrations

---

## 🎬 Project Demo

<p align="center">

<img src="https://media.giphy.com/media/26AHONQ79FdWZhAI0/giphy.gif" width="600">

</p>

*(Replace this GIF with your actual project demo)*

Example demo ideas:
- Sensor readings on serial monitor
- Flame detection alert
- Gas detection warning
- Real-time ESP32 monitoring

---

## 🧠 System Architecture

```
Sensors
   │
   ▼
ESP32 Microcontroller
   │
   ├── Sensor Data Processing
   │
   ├── AI / Sensor Inference Model
   │
   └── Alert System
```

---

## 🔧 Hardware Components

| Component | Purpose |
|--------|--------|
| ESP32 Dev Board | Main microcontroller |
| DHT11 Sensor | Temperature & humidity monitoring |
| MQ2 Sensor | Gas and smoke detection |
| Flame Sensor | Fire detection |
| LED Indicator | Alert notification |
| Power Supply | System power |

---

## 📂 Project Structure

```
SmartEnvironment-iot
│
├── esp32_sensor_inference2.ino   # Main ESP32 program
├── sensor_model.h                # Sensor inference model
├── README.md                     # Project documentation
```

---

## ⚙ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/chandan3669/SmartEnvironment-iot.git
```

---

### 2️⃣ Open in Arduino IDE

Open the file:

```
esp32_sensor_inference2.ino
```

---

### 3️⃣ Install Required Libraries

Install the following libraries in Arduino IDE:

- DHT Sensor Library
- Adafruit Unified Sensor
- WiFi (ESP32)

---

### 4️⃣ Select Board

```
ESP32 Dev Module
```

---

### 5️⃣ Upload Code

Connect the ESP32 and click **Upload**.

---

## 📊 Example Output

Serial Monitor Output:

```
Temperature: 29°C
Humidity: 63%
Gas Level: Safe
Fire Status: No Flame
```

If abnormal condition detected:

```
⚠ ALERT: Smoke detected
⚠ ALERT: Flame detected
```

---

## 🧩 Future Improvements

Possible upgrades for the project:

- ☁ Cloud dashboard monitoring
- 📱 Mobile notification system
- 🤖 AI-based anomaly detection
- 📡 Real-time IoT data streaming
- 📊 Web-based visualization dashboard

---

## 🤝 Contributors

| Name |
|-----|
| **Chandan Kumar Barik** |
| **Subdev514** |

---

## ⭐ Support

If you find this project useful:

⭐ **Star the repository**

and share it with others interested in **IoT and embedded systems**.

---

## 📜 License

This project is open-source and available under the **MIT License**.

---
