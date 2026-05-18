import argparse
import sys
import time
import math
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


# -----------------------------
# Sensor reads
# -----------------------------
def read_pet_sensor():
    global mpr121

    if mpr121 is None:
        return False

    try:
        return mpr121[0].value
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
    """
    Basic first-pass motion detection.
    We will tune these numbers later.
    """
    if gyro_data is None:
        return False

    ax, ay, az = gyro_data["accel"]
    gx, gy, gz = gyro_data["gyro"]

    # Simple crude movement trigger:
    # large gyro movement = robot picked up / shaken / tantrum trigger
    movement_strength = abs(gx) + abs(gy) + abs(gz)

    return movement_strength > 12000


# -----------------------------
# Face state decision
# -----------------------------
def update_face_state(detections, petting=False, gyro_data=None):
    global face

    if face is None:
        return

    if detect_lift_or_tantrum(gyro_data):
        face.set_state("ERROR")
        print("Big movement detected")
        return

    if petting:
        face.set_state("HAPPY")
        print("Petting detected")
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
        face.set_state("LISTENING")
    elif person_seen:
        face.set_state("HAPPY")
    else:
        face.set_state("IDLE")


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
        print("MPR121 touch sensor connected")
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
