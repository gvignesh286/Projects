import requests
from bs4 import BeautifulSoup

# Function to retrieve stock data from marketwatch.com
def get_stock_data(stock_symbol):
  URL = f"https://www.marketwatch.com/investing/stock/{stock_symbol}"
  page = requests.get(URL)
  soup = BeautifulSoup(page.content, 'html.parser')

  # Find the current price and 20-day moving average
  price_element = soup.find(class_="intraday__price")
  if price_element is not None:
    price = float(price_element.text.strip().replace(",", ""))
  else:
    price = 0

  ma_element = soup.find(class_="ma__value")
  if ma_element is not None:
    ma = float(ma_element.text.strip().replace(",", ""))
  else:
    ma = 0

  # Calculate Bollinger bands
  upper_band = ma + 2 * (price - ma)
  lower_band = ma - 2 * (price - ma)

  return price, ma, upper_band, lower_band

# Function to predict whether to buy or sell based on Bollinger bands
def predict_stock_movement(price, ma, upper_band, lower_band):
  if price > upper_band:
    return "sell"
  elif price < lower_band:
    return "buy"
  else:
    return "hold"

# Prompt the user for a stock symbol
stock_symbol = input("Enter a stock symbol: ")

# Retrieve the stock data and make a prediction
price, ma, upper_band, lower_band = get_stock_data(stock_symbol)
prediction = predict_stock_movement(price, ma, upper_band, lower_band)

print(f"Current price: ${price:.2f}")
print(f"20-day moving average: ${ma:.2f}")
print(f"Upper Bollinger band: ${upper_band:.2f}")
print(f"Lower Bollinger band: ${lower_band:.2f}")
print(f"Prediction: {prediction}")
