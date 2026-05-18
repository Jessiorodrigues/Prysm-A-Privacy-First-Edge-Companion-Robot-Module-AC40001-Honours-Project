import time
from gpiozero import DigitalInputDevice


FRONT_IR_PIN = 23  # GPIO 23 = physical pin 16
REAR_IR_PIN = 24   # GPIO 24 = physical pin 18

front_sensor = DigitalInputDevice(FRONT_IR_PIN, pull_up=False)
rear_sensor = DigitalInputDevice(REAR_IR_PIN, pull_up=False)

print("Reflective IR edge sensor test")
print("--------------------------------")
print("Front sensor: GPIO 23 / physical pin 16")
print("Rear sensor:  GPIO 24 / physical pin 18")
print()
print("Move each sensor over a surface, then over an edge/open air.")
print("Turn the small potentiometer on the sensor board to adjust sensitivity.")
print("Press CTRL+C to stop.")
print()

try:
    while True:
        front_value = front_sensor.value
        rear_value = rear_sensor.value

        print(
            "Front DOUT:", front_value,
            "| Rear DOUT:", rear_value
        )

        time.sleep(0.2)

except KeyboardInterrupt:
    print()
    print("Stopped edge sensor test.")
