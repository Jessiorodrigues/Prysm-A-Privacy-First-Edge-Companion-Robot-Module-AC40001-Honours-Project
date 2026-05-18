import time
import board
from adafruit_pca9685 import PCA9685

print("Testing all PCA9685 channels together")

i2c = board.I2C()
pca = PCA9685(i2c, address=0x40)
pca.frequency = 50


def pulse_to_duty(pulse_us):
    return int((pulse_us / 20000.0) * 65535)


def set_all_servos(pulse_us):
    duty = pulse_to_duty(pulse_us)
    print("Setting all channels to", pulse_us, "us")
    for ch in range(16):
        pca.channels[ch].duty_cycle = duty
    time.sleep(2)


try:
    print("Plug ONE servo into any channel.")
    print("Servo power must be ON.")
    input("Press ENTER to start...")

    set_all_servos(1500)
    set_all_servos(1000)
    set_all_servos(2000)
    set_all_servos(1500)

finally:
    print("Turning off PWM")
    for ch in range(16):
        pca.channels[ch].duty_cycle = 0
    pca.deinit()
