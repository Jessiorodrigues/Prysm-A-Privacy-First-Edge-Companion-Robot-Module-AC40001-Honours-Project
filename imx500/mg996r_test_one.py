import time
import board
from adafruit_pca9685 import PCA9685
from adafruit_motor import servo


# -----------------------------
# PCA9685 setup
# -----------------------------
i2c = board.I2C()
pca = PCA9685(i2c, address=0x40)
pca.frequency = 50


# -----------------------------
# CHANGE THIS if your servo is on another channel
# -----------------------------
SERVO_CHANNEL = 1


# MG996R usually works with this pulse range.
# If movement is strange later, we can calibrate these values.
test_servo = servo.Servo(
    pca.channels[SERVO_CHANNEL],
    min_pulse=500,
    max_pulse=2500
)


def move(angle, pause=1.0):
    print("Moving servo to", angle, "degrees")
    test_servo.angle = angle
    time.sleep(pause)


try:
    print("MG996R one-servo test")
    print("Servo channel:", SERVO_CHANNEL)
    print()
    print("Before continuing:")
    print("1. Servo horn/linkage should be removed if possible.")
    print("2. Pi should already be powered.")
    print("3. Turn on servo power/BMS now.")
    print("4. Make sure XL4015/XL4019 output is 5V or 6V, not 12V.")
    print()

    input("Press ENTER to start small safe movement test...")

    # Start at centre
    move(90, 1.5)

    # Small safe movements first
    move(85)
    move(90)
    move(95)
    move(90)

    print()
    print("Small movement test complete.")
    print("If the servo moved safely, you can try a wider test.")
    answer = input("Type yes for wider test, or anything else to stop: ")

    if answer.strip().lower() == "yes":
        move(75)
        move(90)
        move(105)
        move(90)

    print("MG996R test finished.")

finally:
    print("Returning servo to 90 degrees.")
    test_servo.angle = 90
    time.sleep(0.5)
    pca.deinit()
