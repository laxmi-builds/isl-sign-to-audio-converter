import pyttsx3

def speak_output(text):

    if not text:
        return

    gesture_text = {
        "Hello": "Hello",
        "Bye": "Bye",
        "Help": "Help",
        "ILoveYou": "I love you",
        "No": "No",
        "Please": "Please",
        "Sorry": "Sorry",
        "Stop": "Stop",
        "ThankYou": "Thank you",
        "Yes": "Yes"
    }

    speech_text = gesture_text.get(text, text)

    print("Recognized Text:", speech_text)
    print("Speaking...")

    # Create a fresh engine for every recognized gesture
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    engine.setProperty("volume", 1.0)

    engine.say(speech_text)
    engine.runAndWait()

    engine.stop()

    print("Audio completed.")