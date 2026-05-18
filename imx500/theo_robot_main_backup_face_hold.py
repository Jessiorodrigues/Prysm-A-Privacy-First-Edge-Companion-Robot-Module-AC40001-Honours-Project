import argparse
import sys
import time
import math
import subprocess
from functools import lru_cache

import cv2
import board
import adafruit_mpr121
from smbus2 import SMBus

from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics, postprocess_nanodet_detection

sys.path.append("/home/jessio")
from face_engine import FaceEngine


# -----------------------------
# Globals
# -----------------------------
last_detections = []
last_results = None

face = None
mpr121 = None
gyro = None

imx500 = None
picam2 = None
intrinsics = None
args = None

last_pet_state = False
pet_happy_until = 0

last_tantrum_time = 0

face_hold_until = 0
face_held_state = None
last_face_state = None

# Secret capacitive shutdown sequence:
# tap, tap, tap, then hold
touch_started_at = 0
shutdown_tap_count = 0
last_tap_time = 0
shutdown_sequence_until = 0
shutdown_started = False




# -----------------------------
# MPU6500-style raw gyro reader
# -----------------------------
class MPU6500Raw:
    ADDR = 0x68

    PWR_MGMT_1 = 0x6B
    WHO_AM_I = 0x75
    ACCEL_XOUT_H = 0x3B
    GYRO_XOUT_H = 0x43

    def __init__(self, bus_num=1):
        self.bus = SMBus(bus_num)

        who = self.bus.read_byte_data(self.ADDR, self.WHO_AM_I)
        print("Gyro WHO_AM_I:", hex(who))

        # Wake sensor
        self.bus.write_byte_data(self.ADDR, self.PWR_MGMT_1, 0x00)
        time.sleep(0.1)

    def read_word(self, reg):
        high = self.bus.read_byte_data(self.ADDR, reg)
        low = self.bus.read_byte_data(self.ADDR, reg + 1)
        value = (high << 8) | low

        if value >= 0x8000:
            value -= 65536

        return value

    def read(self):
        ax = self.read_word(self.ACCEL_XOUT_H)
        ay = self.read_word(self.ACCEL_XOUT_H + 2)
        az = self.read_word(self.ACCEL_XOUT_H + 4)

        gx = self.read_word(self.GYRO_XOUT_H)
        gy = self.read_word(self.GYRO_XOUT_H + 2)
        gz = self.read_word(self.GYRO_XOUT_H + 4)

        return {
            "accel": (ax, ay, az),
            "gyro": (gx, gy, gz),
        }


# -----------------------------
# Detection object
# -----------------------------
class Detection:
    def __init__(self, coords, category, conf, metadata):
        self.category = category
        self.conf = conf
        self.box = imx500.convert_inference_coords(coords, metadata, picam2)


# -----------------------------
# Camera detection parsing
# -----------------------------
def parse_detections(metadata: dict):
    global last_detections

    bbox_normalization = intrinsics.bbox_normalization
    bbox_order = intrinsics.bbox_order
    threshold = args.threshold
    iou = args.iou
    max_detections = args.max_detections

    np_outputs = imx500.get_outputs(metadata, add_batch=True)
    input_w, input_h = imx500.get_input_size()

    if np_outputs is None:
        return last_detections

    if intrinsics.postprocess == "nanodet":
        boxes, scores, classes = postprocess_nanodet_detection(
            outputs=np_outputs[0],
            conf=threshold,
            iou_thres=iou,
            max_out_dets=max_detections
        )[0]

        from picamera2.devices.imx500.postprocess import scale_boxes
        boxes = scale_boxes(boxes, 1, 1, input_h, input_w, False, False)

    else:
        boxes, scores, classes = np_outputs[0][0], np_outputs[1][0], np_outputs[2][0]

        if bbox_normalization:
            boxes = boxes / input_h

        if bbox_order == "xy":
            boxes = boxes[:, [1, 0, 3, 2]]

    last_detections = [
        Detection(box, category, score, metadata)
        for box, score, category in zip(boxes, scores, classes)
        if score > threshold
    ]

    return last_detections


@lru_cache
def get_labels():
    labels = intrinsics.labels

    if intrinsics.ignore_dash_labels:
        labels = [label for label in labels if label and label != "-"]

    return labels


def draw_detections(request, stream="main"):
    detections = last_results

    if detections is None:
        return

    labels = get_labels()

    with MappedArray(request, stream) as m:
        for detection in detections:
            x, y, w, h = detection.box
            label = f"{labels[int(detection.category)]} ({detection.conf:.2f})"

            cv2.putText(
                m.array,
                label,
                (x + 5, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )

            cv2.rectangle(
                m.array,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )



def safe_shutdown():
    global shutdown_started

    if shutdown_started:
        return

    shutdown_started = True

    print("SAFE SHUTDOWN SEQUENCE STARTED")
    print("Do not press the main power button yet.")

    # Optional face reaction before shutdown
    if face is not None:
        face.set_state("RESPONDING")

    # Later we will add:
    # stop motors
    # move servos to safe pose
    # save robot state

    time.sleep(1)

    print("Shutting down Raspberry Pi safely now...")
    print("TEST MODE: would power off now")
    #subprocess.run(["sudo", "poweroff"])
    
# -----------------------------
# Sensor reads
# -----------------------------
def read_pet_sensor():
    global mpr121
    global last_pet_state, pet_happy_until
    global touch_started_at
    global shutdown_tap_count, last_tap_time, shutdown_sequence_until

    if mpr121 is None:
        return False

    try:
        now = time.time()
        touched = mpr121[0].value

        # If too much time passes, cancel secret shutdown sequence
        if shutdown_tap_count > 0 and now - last_tap_time > 8:
            shutdown_tap_count = 0
            shutdown_sequence_until = 0

        # Touch just started
        if touched and not last_pet_state:
            print("Petting started")
            touch_started_at = now
            pet_happy_until = now + 3.0

        # Touch just stopped
        if not touched and last_pet_state:
            print("Petting stopped")

            touch_duration = now - touch_started_at

            # Count only short taps for shutdown sequence
            if 0.05 <= touch_duration <= 1.2:
                if shutdown_tap_count == 0 or now - last_tap_time <= 2.0:
                    shutdown_tap_count += 1
                else:
                    shutdown_tap_count = 1

                last_tap_time = now

                print("Shutdown tap count:", shutdown_tap_count)

                if shutdown_tap_count >= 3:
                    shutdown_sequence_until = now + 8.0
                    print("Shutdown armed: now hold the touch pad for 4 seconds")

            last_pet_state = touched

        # While still touching, check for shutdown hold
        if touched:
            hold_duration = now - touch_started_at

            if shutdown_tap_count >= 3 and now <= shutdown_sequence_until:
                if hold_duration >= 4.0:
                    safe_shutdown()
                    return False

        last_pet_state = touched

        # Normal petting behaviour
        if touched or now < pet_happy_until:
            return True

        return False

    except Exception as e:
        print("Touch sensor error:", e)
        return False
        
def read_gyro_sensor():
    global gyro

    if gyro is None:
        return None

    try:
        return gyro.read()
    except Exception as e:
        print("Gyro error:", e)
        return None


def detect_lift_or_tantrum(gyro_data):
    global last_tantrum_time

    if gyro_data is None:
        return False

    ax, ay, az = gyro_data["accel"]
    gx, gy, gz = gyro_data["gyro"]

    movement_strength = abs(gx) + abs(gy) + abs(gz)
    now = time.time()

    if movement_strength > 6000 and (now - last_tantrum_time) > 2.0:
        print("Movement strength:", movement_strength)
        last_tantrum_time = now
        return True

    return False
    
    
# -----------------------------
# Face state Helper
# -----------------------------
def set_face_once(state):
    global face, last_face_state

    if face is None:
        return

    if state != last_face_state:
        print("Face state ->", state)
        last_face_state = state

    face.set_state(state)


def hold_face_state(state, seconds=3.0):
    global face_hold_until, face_held_state

    set_face_once(state)
    face_held_state = state
    face_hold_until = time.time() + seconds
# -----------------------------
# Face state decision
# -----------------------------
def update_face_state(detections, petting=False, gyro_data=None):
    global face_hold_until, face_held_state

    if face is None:
        return

    now = time.time()

    # Priority 1: picked up / shaken
    if detect_lift_or_tantrum(gyro_data):
        hold_face_state("ERROR", 3.0)
        print("Big movement detected")
        return

    # Priority 2: petting
    if petting:
        hold_face_state("HAPPY", 3.0)
        return

    # Keep current reaction for 3 seconds
    if now < face_hold_until and face_held_state is not None:
        set_face_once(face_held_state)
        return

    labels = get_labels()
    person_seen = False
    person_large = False

    if detections:
        for detection in detections:
            label_name = labels[int(detection.category)].lower()

            if label_name == "person":
                person_seen = True

                x, y, w, h = detection.box
                box_area = w * h

                if box_area > 180000:
                    person_large = True

    if person_large:
        hold_face_state("LISTENING", 5.0)
    elif person_seen:
        hold_face_state("HAPPY", 5.0)
    else:
     if time.time() > face_hold_until:
        set_face_once("IDLE")

# -----------------------------
# Args
# -----------------------------
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk"
    )
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--max-detections", type=int, default=10)
    parser.add_argument("--bbox-normalization", action=argparse.BooleanOptionalAction)
    parser.add_argument("--bbox-order", choices=["yx", "xy"], default="yx")
    parser.add_argument("--ignore-dash-labels", action=argparse.BooleanOptionalAction)
    parser.add_argument("--postprocess", choices=["", "nanodet"], default=None)
    parser.add_argument("-r", "--preserve-aspect-ratio", action=argparse.BooleanOptionalAction)
    parser.add_argument("--labels", type=str)
    parser.add_argument("--print-intrinsics", action="store_true")
    return parser.parse_args()


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    args = get_args()

    # Setup MPR121
    try:
        i2c = board.I2C()
        mpr121 = adafruit_mpr121.MPR121(i2c, address=0x5A)
        mpr121[0].threshold = 17
        mpr121[0].release_threshold = 15
        print ("MPR121 touch sensor connected")
    except Exception as e:
        mpr121 = None
        print("MPR121 not ready, continuing without touch sensor:", e)

    # Setup MPU6500-style gyro
    try:
        gyro = MPU6500Raw()
        print("MPU6500-style gyro connected")
    except Exception as e:
        gyro = None
        print("Gyro not ready, continuing without gyro:", e)

    # Setup AI camera
    imx500 = IMX500(args.model)
    intrinsics = imx500.network_intrinsics

    if not intrinsics:
        intrinsics = NetworkIntrinsics()
        intrinsics.task = "object detection"

    if intrinsics.labels is None:
        with open("assets/coco_labels.txt", "r") as f:
            intrinsics.labels = f.read().splitlines()

    intrinsics.update_with_defaults()

    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(
        controls={"FrameRate": intrinsics.inference_rate},
        buffer_count=4
    )

    imx500.show_network_fw_progress_bar()
    picam2.start(config, show_preview=True)

    # Start face engine
    face = FaceEngine()
    face.start()
    face.set_state("IDLE")

    picam2.pre_callback = draw_detections

    print("Theo robot main loop started")

    while True:
        last_results = parse_detections(picam2.capture_metadata())

        petting = read_pet_sensor()
        gyro_data = read_gyro_sensor()

        update_face_state(
            detections=last_results,
            petting=petting,
            gyro_data=gyro_data
        )

        time.sleep(0.02)
