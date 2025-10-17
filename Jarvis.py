#import pyttsx3
import pyttsx3
import speech_recognition as sr
import datetime
import wikipedia
import webbrowser
import os
import smtplib
import pywhatkit
import webbrowser as browser
print("initializing Jarvis...")

Master = "Giri"

#setting voice and variables
engine = pyttsx3.init('sapi5')
voices = engine.getProperty('voices')
engine.setProperty('voice', voices[1].id)

#speak function
def speak(text):
    engine.say(text)
    engine.runAndWait()


def wishMe():
    hour = int(datetime.datetime.now().hour)
    print(hour)

    if hour >=0 and hour < 12:
        speak("Good Morning, How may i help you?" + Master)

    elif hour >=12 and hour<18:
        speak("Good afternoon, How may i help you?" + Master)
    
    else:
        speak("Good evening, How may i help you?" + Master)

    #speak("How may i help you today?")

#takes command from user

def takeCommand1():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("listening...")
        speak("listening ")
        audio = r.listen(source)
     
    
    try :
        speak("Recognizing...")
        query = r.recognize_google(audio,)
        print(f"you said: {query}\n")
        speak(f"you said: {query}\n")
    
    except Exception as e:
        speak("i didn't get that, please repeat your question")
        query = None
        takeCommand1()
    
    return query
#main program starts here
wishMe()
query = takeCommand1()

#searching wikipedia
if 'wikipedia' in query.lower():
    speak("searching the web...")
    query = query.replace('wikipedia', '')
    results = wikipedia.summary(query, sentences = 2)
    speak(results)
#open youtube
elif 'open youtube' in query.lower():
    webbrowser.open("youtube.com")  
    chrome = 'c:Program Files (x86)/Google/Chrome/Application/chrome.exe%s'
    # my_browser = browser.get(chrome).open_new_tab('google.com')
    # my_browser.open_new('http://www.youtube.com')
    
      
    
    # url = "youtube.com"
    # chrome = 'c:Program Files (x86)/Google/Chrome/Application/chrome.exe%s'
    # webbrowser.get(chrome_path).open(url)


elif 'search youtube for' or 'play' in query.lower():
    if 'play' in query.lower():
        song = query.replace('play', '')
        speak('playing ' + song)
        pywhatkit.playonyt(song)
    if 'search youtube for' in query.lower():
        search = query.replace('search youtube', '')
        speak('searching youtube for ' + search)
        pywhatkit.playonyt(search)
    

#not working (time)
# elif 'Time' in query.lower():
#     strTime = datetime.datetime.now().strftime('%I:%M:%P')
#     speak("the time is {strTime}")

'''elif 'my email' in query.lower():
    server = smtplib.SMTP('smtp.gmail.com', 587)
    server.ehlo()
    server.starttls()
    server.login('email', 'password')
    #server.sendmail'''
    
