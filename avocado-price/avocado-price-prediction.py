import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import seaborn as sns
from prophet import Prophet

# loading the dataset
avocado_df = pd.read_csv('./dataset/avocado.csv')

# extracting only the columns we want 
avocado_prophet_df = avocado_df[['Date', 'AveragePrice']]

# renaming the columns so the prophet model will run 
avocado_prophet_df = avocado_prophet_df.rename(columns = {'Date':'ds', 'AveragePrice':'y'})

# making predictions using the prophet model
m = Prophet()
m.fit(avocado_prophet_df)

## predicting the price of avocado for the next year 
future = m.make_future_dataframe(periods = 365)
forecast = m.predict(future)

## plotting the graph 
# figure = m.plot(forecast , xlabel = 'Date' , ylabel = 'Price')
figure = m.plot_components(forecast)

# predicting for a specific region "West" regin

avocado_sample_df = avocado_df[avocado_df['region'] == 'West']

avocado_sample_df = avocado_sample_df.sort_values('Date')

## renaming the columns

avocado_sample_df = avocado_sample_df.rename(columns={'Date':'ds', 'AveragePrice':'y'})

m = Prophet()         # instantiating the model
m.fit(avocado_sample_df)         # trainig the model with the dataset

future = m.make_future_dataframe(periods = 1095)   # which future you want to predict (predict for the next 3 years) 
forecast = m.predict(future)            # predicting the values for next year

figure = m.plot(forecast , xlabel = 'Date' , ylabel = 'Price')
figure = m.plot_components(forecast)
