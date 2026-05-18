import argparse
import sys
import time
import math
import subprocess
import tempfile
import os
import threading
import queue
import select
from functools import lru_cache

import cv2
import board
import adafruit_mpr121
from smbus2 import SMBus
from adafruit_pca9685 import PCA9685
from adafruit_motor import servo

from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics, postprocess_nanodet_detection
from gpiozero import LED, DigitalInputDevice
import numpy as np
import sounddevice as sd
import openwakeword
from openwakeword.model import Model

sys.path.append("/home/jessio")
from face_engine import FaceEngine
from theo_personality import TheoPersonality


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
face_hold_priority = 0
last_face_state = None


personality = None

camera_led = None 
# Piper voice globals
PIPER_BIN = "/home/jessio/piper/piper/piper"
PIPER_MODEL = "/home/jessio/piper/piper/en_US-lessac-medium.onnx"
AUDIO_DEVICE = "plughw:2,0"

speech_queue = queue.Queue()
speech_thread = None
speech_running = False

last_speech_pet_time = 0
last_speech_person_time = 0
last_speech_tantrum_time = 0
last_speech_edge_time = 0
last_speech_shutdown_time = 0

SPEECH_COOLDOWN = 6.0

# Wake word globals
wake_word_active_until = 0
WAKE_WORD_HOLD_SECONDS = 6.0
last_wake_word_time = 0
WAKE_WORD_COOLDOWN = 4.0
# Real microphone wake word settings
MIC_DEVICE = "plughw:3,0"
WAKE_SAMPLE_RATE = 16000
WAKE_FRAME_SIZE = 1280
WAKE_THRESHOLD = 0.5

wake_thread = None
wake_running = False
wake_model = None

# Servo globals
pca = None
left_arm = None
right_arm = None
left_neck = None
right_neck = None

last_servo_pet_time = 0
last_servo_person_time = 0
last_servo_tantrum_time = 0
last_servo_edge_time = 0

SERVO_ACTION_COOLDOWN = 4.0

# PCA9685 servo channels
LEFT_ARM_CHANNEL = 0
RIGHT_ARM_CHANNEL = 1
LEFT_NECK_CHANNEL = 2
RIGHT_NECK_CHANNEL = 3

# IR edge sensor globals
front_edge_sensor = None
rear_edge_sensor = None

FRONT_IR_PIN = 23  # GPIO 23, physical pin 16
REAR_IR_PIN = 24   # GPIO 24, physical pin 18

# Change these after testing if your sensors are inverted.
# Some LM393 modules output 0 when surface is detected.
FRONT_EDGE_ACTIVE_VALUE = 1
REAR_EDGE_ACTIVE_VALUE = 0


FACE_PRIORITY = {
    "IDLE": 0,
    "LISTENING": 1,
    "RESPONDING": 1,
    "HAPPY": 2,
    "ERROR": 3,
}

REACTION_HOLD_SECONDS = 4.0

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

#------------------------------
# def setup_camera led
#------------------------------
CAMERA_LED_PIN = 17

     
def setup_camera_led():
    global camera_led
    
    try:
        camera_led = LED(CAMERA_LED_PIN)
        camera_led_off()
        print("Camera LED ready on GPIO", CAMERA_LED_PIN)
    except Exception as e:
        camera_led = None
        print("Camera LED not ready", e)
        
def  camera_led_on():
    if camera_led is not None:
        camera_led.on()
        print("Camera LED ON")
        
def camera_led_off():
    if camera_led is not None:
        camera_led.off()
        print("Camera LED OFF")
        


# -----------------------------
# Piper voice
# -----------------------------
def piper_worker():
    global speech_running

    while speech_running:
        try:
            text = speech_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        if text is None:
            break

        print("Theo says:", text)

        wav_path = None

        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name

            subprocess.run(
                [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", wav_path],
                input=text,
                text=True,
                check=True
            )

            subprocess.run(
                ["aplay", "-D", AUDIO_DEVICE, wav_path],
                check=True
            )

        except Exception as e:
            print("Piper speech error:", e)

        finally:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)




# -----------------------------
# Wake word behaviour
# -----------------------------
def handle_wake_word():
    global wake_word_active_until, last_wake_word_time

    now = time.time()

    if now - last_wake_word_time < WAKE_WORD_COOLDOWN:
        return

    print("WAKE WORD TRIGGERED")

    last_wake_word_time = now
    wake_word_active_until = now + WAKE_WORD_HOLD_SECONDS

    hold_face_state("LISTENING", WAKE_WORD_HOLD_SECONDS, priority=2, force=True)
    neck_attention()
    speak_async("I'm listening.")
    
    
def wake_word_worker():
    global wake_running, wake_model

    print("Wake word thread starting...")

    try:
        print("Downloading/loading openWakeWord models...")
        openwakeword.utils.download_models()

        wake_model = Model()

        print("Wake word model ready")
        print("Listening on microphone:", MIC_DEVICE)

        with sd.RawInputStream(
            device=MIC_DEVICE,
            samplerate=WAKE_SAMPLE_RATE,
            blocksize=WAKE_FRAME_SIZE,
            dtype="int16",
            channels=1
        ) as stream:

            while wake_running:
                audio_bytes, overflowed = stream.read(WAKE_FRAME_SIZE)

                if overflowed:
                    print("Wake word audio overflow")

                audio = np.frombuffer(audio_bytes, dtype=np.int16)
                prediction = wake_model.predict(audio)

                best_name = None
                best_score = 0.0

                for name, score in prediction.items():
                    if score > best_score:
                        best_name = name
                        best_score = score

                # Debug print only when it hears something somewhat close
                if best_name is not None and best_score > 0.2:
                    print("Wake candidate:", best_name, round(best_score, 3))

                if best_name is not None and best_score >= WAKE_THRESHOLD:
                    print("WAKE WORD DETECTED:", best_name, round(best_score, 3))
                    handle_wake_word()
                    time.sleep(1.0)

    except Exception as e:
        print("Wake word error:", e)


def setup_wake_word():
    global wake_thread, wake_running

    wake_running = True
    wake_thread = threading.Thread(target=wake_word_worker, daemon=True)
    wake_thread.start()
    print("Wake word thread launched")


def stop_wake_word():
    global wake_running

    wake_running = False
    print("Wake word stopping")

def setup_voice():
    global speech_thread, speech_running

    speech_running = True
    speech_thread = threading.Thread(target=piper_worker, daemon=True)
    speech_thread.start()
    print("Piper voice thread started")


def speak_async(text):
    if not speech_running:
        return

    try:
        speech_queue.put_nowait(text)
    except Exception as e:
        print("Speech queue error:", e)


def stop_voice():
    global speech_running

    speech_running = False

    try:
        speech_queue.put_nowait(None)
    except Exception:
        pass
             
# -----------------------------
# Servo setup and motions
# -----------------------------
def setup_servos():
    global pca, left_arm, right_arm, left_neck, right_neck

    try:
        i2c = board.I2C()
        pca = PCA9685(i2c, address=0x40)
        pca.frequency = 50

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

        print("PCA9685 servos ready")
        safe_pose()

    except Exception as e:
        pca = None
        left_arm = None
        right_arm = None
        left_neck = None
        right_neck = None
        print("Servos not ready, continuing without servos:", e)


def clamp(value, low=0, high=180):
    return max(low, min(high, value))


def set_servo_angle(servo_obj, angle, name="servo"):
    if servo_obj is None:
        return

    angle = clamp(angle)
    print(name, "->", angle)

    try:
        servo_obj.angle = angle
    except Exception as e:
        print(name, "servo error:", e)


def safe_pose():
    print("Servo safe pose")

    set_servo_angle(left_arm, 90, "left_arm")
    set_servo_angle(right_arm, 90, "right_arm")
    set_servo_angle(left_neck, 90, "left_neck")
    set_servo_angle(right_neck, 90, "right_neck")


def arms_rest():
    set_servo_angle(left_arm, 90, "left_arm")
    set_servo_angle(right_arm, 90, "right_arm")


def neck_rest():
    set_servo_angle(left_neck, 90, "left_neck")
    set_servo_angle(right_neck, 90, "right_neck")


def arms_greet():
    print("Servo action: arms greet")

    set_servo_angle(left_arm, 70, "left_arm")
    set_servo_angle(right_arm, 110, "right_arm")
    time.sleep(0.35)

    set_servo_angle(left_arm, 95, "left_arm")
    set_servo_angle(right_arm, 85, "right_arm")
    time.sleep(0.35)

    set_servo_angle(left_arm, 90, "left_arm")
    set_servo_angle(right_arm, 90, "right_arm")


def neck_attention():
    print("Servo action: neck attention")

    set_servo_angle(left_neck, 82, "left_neck")
    set_servo_angle(right_neck, 98, "right_neck")
    time.sleep(0.25)

    set_servo_angle(left_neck, 90, "left_neck")
    set_servo_angle(right_neck, 90, "right_neck")


def neck_look_offset(offset_degrees):
    """
    offset_degrees:
      0 = centre
      positive = one direction
      negative = other direction

    Neck range is clamped to 45 degrees either side of centre.
    """

    offset_degrees = clamp(offset_degrees, -45, 45)

    left_angle = 90 + offset_degrees
    right_angle = 180 - left_angle

    set_servo_angle(left_neck, left_angle, "left_neck")
    set_servo_angle(right_neck, right_angle, "right_neck")


def tantrum_motion():
    print("Servo action: tantrum motion")

    for i in range(3):
        set_servo_angle(left_arm, 70, "left_arm")
        set_servo_angle(right_arm, 110, "right_arm")
        set_servo_angle(left_neck, 78, "left_neck")
        set_servo_angle(right_neck, 102, "right_neck")
        time.sleep(0.18)

        set_servo_angle(left_arm, 110, "left_arm")
        set_servo_angle(right_arm, 70, "right_arm")
        set_servo_angle(left_neck, 102, "left_neck")
        set_servo_angle(right_neck, 78, "right_neck")
        time.sleep(0.18)

    safe_pose()


def edge_react_motion():
    print("Servo action: edge warning")

    set_servo_angle(left_arm, 60, "left_arm")
    set_servo_angle(right_arm, 120, "right_arm")
    set_servo_angle(left_neck, 90, "left_neck")
    set_servo_angle(right_neck, 90, "right_neck")
    time.sleep(0.4)

    safe_pose()
    
    
    
# -----------------------------
# IR reflective edge sensors
# -----------------------------
def setup_edge_sensors():
    global front_edge_sensor, rear_edge_sensor

    try:
        front_edge_sensor = DigitalInputDevice(FRONT_IR_PIN, pull_up=False)
        print("Front IR edge sensor ready on GPIO", FRONT_IR_PIN)
    except Exception as e:
        front_edge_sensor = None
        print("Front IR edge sensor not ready:", e)

    try:
        rear_edge_sensor = DigitalInputDevice(REAR_IR_PIN, pull_up=False)
        print("Rear IR edge sensor ready on GPIO", REAR_IR_PIN)
    except Exception as e:
        rear_edge_sensor = None
        print("Rear IR edge sensor not ready:", e)


def read_edge_sensors():
    front_edge = False
    rear_edge = False

    try:
        if front_edge_sensor is not None:
            front_edge = front_edge_sensor.value == FRONT_EDGE_ACTIVE_VALUE
    except Exception as e:
        print("Front IR read error:", e)

    try:
        if rear_edge_sensor is not None:
            rear_edge = rear_edge_sensor.value == REAR_EDGE_ACTIVE_VALUE
    except Exception as e:
        print("Rear IR read error:", e)

    return front_edge, rear_edge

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
    speak_async("Going to sleep.")

    # Optional face reaction before shutdown
    if face is not None:
        face.set_state("RESPONDING")

    # Later we will add:
    # stop motors
    # move servos to safe pose
    # save robot state
    safe_pose()
    time.sleep(1)

    print("Shutting down Raspberry Pi safely now...")
    camera_led_off()
    stop_wake_word()
    print("TEST MODE: would power off now")
    stop_voice()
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
            pet_happy_until = now + REACTION_HOLD_SECONDS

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

    # Start at 4000. If it still feels too insensitive, try 3000.
    if movement_strength > 4000 and (now - last_tantrum_time) > 1.0:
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


def hold_face_state(state, seconds=REACTION_HOLD_SECONDS, priority=None, force=False):
    global face_hold_until, face_held_state, face_hold_priority

    now = time.time()

    if priority is None:
        priority = FACE_PRIORITY.get(state, 0)

    # Do not allow low-priority events to interrupt stronger active reactions.
    if not force and now < face_hold_until:
        if priority < face_hold_priority:
            return

    set_face_once(state)
    face_held_state = state
    face_hold_priority = priority
    face_hold_until = now + seconds
    
    
    
def keyboard_wake_word_test():
    """
    Temporary wake word simulator.
    Press W then ENTER in the terminal to trigger wake-word behaviour.
    Later this will be replaced by the real microphone wake-word thread.
    """
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0)
        if readable:
            command = sys.stdin.readline().strip().lower()

            if command == "w":
                handle_wake_word()

    except Exception as e:
        print("Keyboard wake test error:", e)
        
        
        
def run_personality_action(action, priority=1, force=False):
    if action is None:
        return

    face_state = action.get("face", None)
    speech = action.get("say", "")
    motion = action.get("motion", "NONE")

    if face_state:
        hold_face_state(face_state, REACTION_HOLD_SECONDS, priority=priority, force=force)

    if speech:
        speak_async(speech)

    if motion == "ARMS_GREET":
        arms_greet()
    elif motion == "NECK_ATTENTION":
        neck_attention()
    elif motion == "TANTRUM":
        tantrum_motion()
    elif motion == "EDGE_REACT":
        edge_react_motion()
    elif motion == "NONE":
        pass
    else:
        print("Unknown personality motion ignored:", motion)
        
# -----------------------------
# Face state decision
# -----------------------------
def update_face_state(detections, petting=False, gyro_data=None, front_edge=False, rear_edge=False):
    global face_hold_until, face_held_state, face_hold_priority
    global last_servo_pet_time, last_servo_person_time, last_servo_tantrum_time, last_servo_edge_time
    global last_speech_pet_time, last_speech_person_time, last_speech_tantrum_time, last_speech_edge_time

    if face is None:
        return

    now = time.time()
        # Wake word listening mode hold
    if now < wake_word_active_until:
        set_face_once("LISTENING")
        return

    # Highest priority: edge sensor warning
    if front_edge or rear_edge:
        hold_face_state("ERROR", REACTION_HOLD_SECONDS, priority=3, force=True)

        if now - last_speech_edge_time > SPEECH_COOLDOWN:
            speak_async("Whoa. I found an edge.")
            last_speech_edge_time = now

        if now - last_servo_edge_time > SERVO_ACTION_COOLDOWN:
            print("EDGE DETECTED front:", front_edge, "rear:", rear_edge)
            edge_react_motion()
            last_servo_edge_time = now

        return

    # Priority 3: picked up / shaken / tantrum
    if detect_lift_or_tantrum(gyro_data):
        hold_face_state("ERROR", REACTION_HOLD_SECONDS, priority=3, force=True)
        print("Big movement detected")

        if now - last_speech_tantrum_time > SPEECH_COOLDOWN:
            speak_async("Hey. Put me down.")
            last_speech_tantrum_time = now

        if now - last_servo_tantrum_time > SERVO_ACTION_COOLDOWN:
            tantrum_motion()
            last_servo_tantrum_time = now

        return

    # Priority 2: petting
    if petting:
        hold_face_state("HAPPY", REACTION_HOLD_SECONDS, priority=2, force=True)

        if now - last_speech_pet_time > SPEECH_COOLDOWN:
            speak_async("I like that.")
            last_speech_pet_time = now

        if now - last_servo_pet_time > SERVO_ACTION_COOLDOWN:
            arms_greet()
            last_servo_pet_time = now

        return

    # If a high-priority reaction is still active, keep showing it.
    if now < face_hold_until and face_held_state is not None:
        set_face_once(face_held_state)
        return

    labels = get_labels()
    person_seen = False
    person_large = False
    person_box = None

    if detections:
        for detection in detections:
            label_name = labels[int(detection.category)].lower()

            if label_name == "person":
                person_seen = True
                person_box = detection.box

                x, y, w, h = detection.box
                box_area = w * h

                if box_area > 180000:
                    person_large = True

    # Priority 1: camera/person reactions
    if person_large:
        hold_face_state("LISTENING", REACTION_HOLD_SECONDS, priority=1)

        if now - last_speech_person_time > SPEECH_COOLDOWN:
            speak_async("Hi. I see you.")
            last_speech_person_time = now

        if now - last_servo_person_time > SERVO_ACTION_COOLDOWN:
            neck_attention()
            last_servo_person_time = now

    elif person_seen:
        hold_face_state("HAPPY", REACTION_HOLD_SECONDS, priority=1)

        if now - last_speech_person_time > SPEECH_COOLDOWN:
            speak_async("Hello.")
            last_speech_person_time = now

        if now - last_servo_person_time > SERVO_ACTION_COOLDOWN:
            neck_attention()
            last_servo_person_time = now

    else:
        face_held_state = None
        face_hold_priority = 0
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
    parser.add_argument("--threshold", type=float, default=0.45)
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
    
    personality = TheoPersonality()
    print("Theo personality layer ready")
    
    setup_camera_led()
    setup_voice()
    setup_edge_sensors()
    setup_servos()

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
    camera_led_on()

    # Start face engine
    face = FaceEngine()
    face.start()
    face.set_state("IDLE")
    
    setup_wake_word()


    picam2.pre_callback = draw_detections

    print("Theo robot main loop started")

    while True:
        keyboard_wake_word_test()

        last_results = parse_detections(picam2.capture_metadata())

        petting = read_pet_sensor()
        gyro_data = read_gyro_sensor()
        front_edge, rear_edge = read_edge_sensors()

        update_face_state(
            detections=last_results,
            petting=petting,
            gyro_data=gyro_data,
            front_edge=front_edge,
            rear_edge=rear_edge
        )

        time.sleep(0.02)
