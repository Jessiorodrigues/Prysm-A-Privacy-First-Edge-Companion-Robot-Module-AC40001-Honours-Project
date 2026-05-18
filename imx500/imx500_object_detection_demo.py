import argparse
import sys
import board
import adafruit_mpr121
from functools import lru_cache

import cv2

from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics, postprocess_nanodet_detection

sys.path.append("/home/jessio")
from face_engine import FaceEngine


last_detections = []
last_results = None
face = None
mpr121 = None


class Detection:
    def __init__(self, coords, category, conf, metadata):
        self.category = category
        self.conf = conf
        self.box = imx500.convert_inference_coords(coords, metadata, picam2)


def parse_detections(metadata: dict):
    global last_detections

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

        if intrinsics.bbox_normalization:
            boxes = boxes / input_h

        if intrinsics.bbox_order == "xy":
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


def update_face_state(detections):
    global face

    if face is None:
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


def read_pet_sensor():
    global mpr121

    if mpr121 is None:
        return False

    try:
        return mpr121[0].value
    except Exception as e:
        print("Touch sensor error:", e)
        return False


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


if __name__ == "__main__":
    args = get_args()

    try:
        i2c = board.I2C()
        while not i2c.try_lock():
            pass
        i2c.unlock()

        mpr121 = adafruit_mpr121.MPR121(i2c, address=0x5A)
        print("MPR121 touch sensor connected")
    except Exception as e:
        mpr121 = None
        print("MPR121 not ready, continuing without touch sensor:", e)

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

    face = FaceEngine()
    face.start()
    face.set_state("IDLE")

    picam2.pre_callback = draw_detections

    while True:
        last_results = parse_detections(picam2.capture_metadata())

        if read_pet_sensor():
            face.set_state("HAPPY")
            print("Petting detected!")
        else:
            update_face_state(last_results)
