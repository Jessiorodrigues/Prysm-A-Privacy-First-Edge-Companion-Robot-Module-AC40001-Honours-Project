import random
import time


class TheoPersonality:
    def __init__(self):
        self.mood = "curious"
        self.interaction_count = 0
        self.last_event_time = 0

    def respond(self, event, context=None):
        """
        Returns a safe action dictionary.

        event examples:
          petting
          person_seen
          person_large
          tantrum
          edge
          wake_word
          idle
        """

        if context is None:
            context = {}

        self.interaction_count += 1
        self.last_event_time = time.time()

        if event == "petting":
            self.mood = "happy"
            return {
                "say": random.choice([
                    "I like that.",
                    "That feels nice.",
                    "Thank you.",
                ]),
                "face": "HAPPY",
                "motion": "ARMS_GREET",
            }

        if event == "person_seen":
            self.mood = "curious"
            return {
                "say": random.choice([
                    "Hello.",
                    "Hi. I see you.",
                    "You are here.",
                ]),
                "face": "HAPPY",
                "motion": "NECK_ATTENTION",
            }

        if event == "person_large":
            self.mood = "listening"
            return {
                "say": random.choice([
                    "I am listening.",
                    "You are close.",
                    "Hi there.",
                ]),
                "face": "LISTENING",
                "motion": "NECK_ATTENTION",
            }

        if event == "tantrum":
            self.mood = "upset"
            return {
                "say": random.choice([
                    "Hey. Put me down.",
                    "Careful.",
                    "I do not like being shaken.",
                ]),
                "face": "ERROR",
                "motion": "TANTRUM",
            }

        if event == "edge":
            self.mood = "cautious"
            return {
                "say": random.choice([
                    "Whoa. I found an edge.",
                    "Careful. There is an edge.",
                    "Stopping now.",
                ]),
                "face": "ERROR",
                "motion": "EDGE_REACT",
            }

        if event == "wake_word":
            self.mood = "listening"
            return {
                "say": random.choice([
                    "I'm listening.",
                    "Yes?",
                    "I heard you.",
                ]),
                "face": "LISTENING",
                "motion": "NECK_ATTENTION",
            }

        return {
            "say": "",
            "face": "IDLE",
            "motion": "NONE",
        }
