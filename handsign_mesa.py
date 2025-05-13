from mesa import Agent, Model
from mesa.time import RandomActivation
from gui_twoway import on_hand_sign_to_text, speech_to_hand_sign


class TranslatorAgent(Agent):
    def __init__(self, unique_id, model, action):
        super().__init__(unique_id, model)
        self.action = action  

    def step(self):
        if self.action == "hand_to_text":
            print("Agent triggered: Hand sign to text conversion")
            on_hand_sign_to_text()
        elif self.action == "speech_to_hand":
            print("Agent triggered: Speech to hand sign conversion")
            speech_to_hand_sign()



class TranslatorModel(Model):
    def __init__(self):
        self.schedule = RandomActivation(self)

        self.schedule.add(TranslatorAgent(1, self, "hand_to_text"))
        self.schedule.add(TranslatorAgent(2, self, "speech_to_hand"))

    def step(self):
        self.schedule.step()

def start_agent_based_model():
    translator_model = TranslatorModel()
    translator_model.step()

