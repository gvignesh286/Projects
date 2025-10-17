import json
from bs4 import BeautifulSoup
import requests
import time
import datetime
import smtplib

headers = { "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/98.0.4758.102 Safari/537.36", "X-Amzn-Trace-Id": "Root=1-621c23e9-2a2ef5ad0c91bfd05aeecb96"}
URL = "https://www.amazon.com/Beats-Solo3-Wireless-Ear-Headphones/dp/B07YVYZ8T5/ref=sr_1_1_sspa?crid=2ET1VMY7G6CDJ&keywords=beats&qid=1648743111&sprefix=beat%2Caps%2C607&sr=8-1-spons&psc=1&spLa=ZW5jcnlwdGVkUXVhbGlmaWVyPUEyWERTTVhCWDlYNjMyJmVuY3J5cHRlZElkPUEwODgzNjkwMU5GUTM4NEw3SlVPRyZlbmNyeXB0ZWRBZElkPUEwMzI2MzE3MUZTTEIyODFWQTdGQiZ3aWRnZXROYW1lPXNwX2F0ZiZhY3Rpb249Y2xpY2tSZWRpcmVjdCZkb05vdExvZ0NsaWNrPXRydWU="
page  = requests.get(URL, headers= headers)

Soup1 = BeautifulSoup(page.content, "html.parser")
soup2 = BeautifulSoup(Soup1.prettify(), "html.parser")

# title = soup2.find(id = 'productTitle').get_text()


try:
    # price = soup2.find(id="a-price-whole").get_text()
    title = soup2.find(id = 'productTitle').get_text()

    print(title)
except AttributeError:
    print(title)

    # print(price)



