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
# Channel map
# -----------------------------
LEFT_ARM_CHANNEL = 0
RIGHT_ARM_CHANNEL = 1
LEFT_NECK_CHANNEL = 2
RIGHT_NECK_CHANNEL = 3


# -----------------------------
# Servo setup
# -----------------------------
left_arm = servo.Servo(
    pca.channels[LEFT_ARM_CHANNEL],
    min_pulse=500,
    max_pulse=2500
)

right_arm = servo.Servo(
    pca.channels[RIGHT_ARM_CHANNEL],
    min_pulse=500,
    max_pulse=2500
)

left_neck = servo.Servo(
    pca.channels[LEFT_NECK_CHANNEL],
    min_pulse=500,
    max_pulse=2500
)

right_neck = servo.Servo(
    pca.channels[RIGHT_NECK_CHANNEL],
    min_pulse=500,
    max_pulse=2500
)


# -----------------------------
# Safety helpers
# -----------------------------
def clamp(angle, low=0, high=180):
    return max(low, min(high, angle))


def set_servo(s, angle, name="servo"):
    angle = clamp(angle)
    print(name, "->", angle)
    s.angle = angle


def pause(seconds=0.8):
    time.sleep(seconds)


# -----------------------------
# Basic poses
# -----------------------------
def safe_pose():
    print("SAFE POSE")

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")

    pause(1.5)


def arms_rest():
    print("ARMS REST")

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")

    pause(1.0)


def neck_rest():
    print("NECK REST")

    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")

    pause(1.0)


# -----------------------------
# Arm movement tests
# -----------------------------
def arms_small_test():
    print("ARMS SMALL TEST")

    set_servo(left_arm, 80, "left_arm")
    set_servo(right_arm, 100, "right_arm")
    pause(1.0)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    pause(1.0)

    set_servo(left_arm, 100, "left_arm")
    set_servo(right_arm, 80, "right_arm")
    pause(1.0)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    pause(1.0)


def arms_medium_test():
    print("ARMS MEDIUM TEST")

    set_servo(left_arm, 60, "left_arm")
    set_servo(right_arm, 120, "right_arm")
    pause(1.0)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    pause(1.0)

    set_servo(left_arm, 120, "left_arm")
    set_servo(right_arm, 60, "right_arm")
    pause(1.0)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    pause(1.0)


def arms_large_test():
    print("ARMS LARGE TEST")

    print("WARNING: only continue if arms medium test was safe.")
    input("Press ENTER for larger arm movement, or CTRL+C to cancel...")

    set_servo(left_arm, 45, "left_arm")
    set_servo(right_arm, 135, "right_arm")
    pause(1.2)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    pause(1.2)

    set_servo(left_arm, 135, "left_arm")
    set_servo(right_arm, 45, "right_arm")
    pause(1.2)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    pause(1.2)


# -----------------------------
# Neck movement tests
# -----------------------------
def neck_small_test():
    print("NECK SMALL TEST")

    # Neck servos are facing opposite directions,
    # so they are mirrored.
    set_servo(left_neck, 85, "left_neck")
    set_servo(right_neck, 95, "right_neck")
    pause(1.0)

    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.0)

    set_servo(left_neck, 95, "left_neck")
    set_servo(right_neck, 85, "right_neck")
    pause(1.0)

    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.0)


def neck_medium_test():
    print("NECK MEDIUM TEST")

    # Medium mirrored movement.
    # Stop immediately if the servos fight, buzz loudly, or bind.
    set_servo(left_neck, 75, "left_neck")
    set_servo(right_neck, 105, "right_neck")
    pause(1.2)

    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.2)

    set_servo(left_neck, 105, "left_neck")
    set_servo(right_neck, 75, "right_neck")
    pause(1.2)

    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.2)


def neck_large_test():
    print("NECK LARGE TEST")

    print("WARNING: only continue if neck medium test was safe.")
    print("If the neck linkages are attached, keep your hand near the power switch.")
    input("Press ENTER for larger neck movement, or CTRL+C to cancel...")

    set_servo(left_neck, 65, "left_neck")
    set_servo(right_neck, 115, "right_neck")
    pause(1.5)

    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.5)

    set_servo(left_neck, 115, "left_neck")
    set_servo(right_neck, 65, "right_neck")
    pause(1.5)

    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.5)


# -----------------------------
# Robot-like motions
# -----------------------------
def happy_greet():
    print("HAPPY GREET")

    set_servo(left_arm, 70, "left_arm")
    set_servo(right_arm, 110, "right_arm")
    set_servo(left_neck, 88, "left_neck")
    set_servo(right_neck, 92, "right_neck")
    pause(1.0)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.0)


def bigger_happy_greet():
    print("BIGGER HAPPY GREET")

    set_servo(left_arm, 55, "left_arm")
    set_servo(right_arm, 125, "right_arm")
    set_servo(left_neck, 82, "left_neck")
    set_servo(right_neck, 98, "right_neck")
    pause(1.0)

    set_servo(left_arm, 75, "left_arm")
    set_servo(right_arm, 105, "right_arm")
    set_servo(left_neck, 98, "left_neck")
    set_servo(right_neck, 82, "right_neck")
    pause(1.0)

    set_servo(left_arm, 90, "left_arm")
    set_servo(right_arm, 90, "right_arm")
    set_servo(left_neck, 90, "left_neck")
    set_servo(right_neck, 90, "right_neck")
    pause(1.0)


def tantrum_motion():
    print("TANTRUM MOTION")

    for i in range(3):
        set_servo(left_arm, 70, "left_arm")
        set_servo(right_arm, 110, "right_arm")
        set_servo(left_neck, 78, "left_neck")
        set_servo(right_neck, 102, "right_neck")
        pause(0.25)

        set_servo(left_arm, 110, "left_arm")
        set_servo(right_arm, 70, "right_arm")
        set_servo(left_neck, 102, "left_neck")
        set_servo(right_neck, 78, "right_neck")
        pause(0.25)

    safe_pose()


# -----------------------------
# Main test sequence
# -----------------------------
try:
    print("All 4 servo test")
    print("----------------")
    print("Channels:")
    print("0 = left arm MG90S")
    print("1 = right arm MG90S")
    print("2 = left neck MG996R")
    print("3 = right neck MG996R")
    print()
    print("IMPORTANT SAFETY:")
    print("1. Keep servo power at a safe voltage.")
    print("2. If all 4 servos share one rail, 5V is safest for MG90S.")
    print("3. MG996R can use 6V, but MG90S may not like 6V depending on model/clone.")
    print("4. Stop immediately if a servo buzzes loudly, gets hot, or binds.")
    print("5. For neck servos, do not allow the two servos to fight each other.")
    print()

    input("Press ENTER to move all servos to safe 90-degree pose...")
    safe_pose()

    input("Press ENTER to test arms small movement...")
    arms_small_test()

    input("Press ENTER to test neck small movement...")
    neck_small_test()

    input("Press ENTER to test arms medium movement...")
    arms_medium_test()

    input("Press ENTER to test neck medium movement...")
    neck_medium_test()

    answer = input("Type yes to test larger arm movement, or anything else to skip: ")
    if answer.strip().lower() == "yes":
        arms_large_test()

    answer = input("Type yes to test larger neck movement, or anything else to skip: ")
    if answer.strip().lower() == "yes":
        neck_large_test()

    input("Press ENTER to test happy greet movement...")
    happy_greet()

    answer = input("Type yes to test bigger happy greet, or anything else to skip: ")
    if answer.strip().lower() == "yes":
        bigger_happy_greet()

    answer = input("Type yes to test tantrum motion, or anything else to skip: ")
    if answer.strip().lower() == "yes":
        tantrum_motion()

    print("All 4 servo test complete.")

finally:
    print("Returning to safe pose.")
    safe_pose()
    pca.deinit()
    print("PCA9685 deinitialised.")
