import time 
from gpiozero import LED

camera_led = LED(17)

print("LED ON")
camera_led.on()
time.sleep(3)

print("LED OFF")
camera_led.off()
time.sleep(1)


