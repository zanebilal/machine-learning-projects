<<<<<<< HEAD
import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt
from prophet import Prophet


# laoding the data
chicago_df_1 = pd.read_csv('dataset/Chicago_Crimes_2001_to_2004.csv',  on_bad_lines="skip" )
chicago_df_2 = pd.read_csv('dataset/Chicago_Crimes_2005_to_2007.csv',  on_bad_lines="skip" )
chicago_df_3 = pd.read_csv('dataset/Chicago_Crimes_2008_to_2011.csv',  on_bad_lines="skip")
chicago_df_4 = pd.read_csv('dataset/Chicago_Crimes_2012_to_2017.csv',  on_bad_lines="skip")

# concatinating the datasets into one dataset
chicago_df = pd.concat([chicago_df_1, chicago_df_2, chicago_df_3, chicago_df_4])

# dropping the unnecessary columns 
chicago_df.drop(['Unnamed: 0', 'Case Number', 'ID', 'IUCR', 'X Coordinate', 'Y Coordinate', 'Updated On', 'Year', 'FBI Code', 'Beat', 'Ward', 'Community Area', 'Location', 'District', 'Latitude', 'Longitude'], inplace = True, axis = 1)

# formatting the date of the crimes 
chicago_df.Date = pd.to_datetime(chicago_df.Date, format = '%m/%d/%Y %I:%M:%S %p')

chicago_df.index = pd.DatetimeIndex(chicago_df.Date)

# preparing the data
## resetting the index of the month  
chicago_prophet = chicago_df.resample('ME').size().reset_index()

## identifying the columns with appropriate names
chicago_prophet.columns = ['Date' , 'Crime count']

## renaming the columns 
chicago_prophet_df = chicago_prophet.rename(columns = {'Date' : 'ds' , 'Crime count' : 'y'})

# making prediction
## instantiating the prophet class
m = Prophet()
m.fit(chicago_prophet_df)

## predicting the future values of the next 4 years 
future = m.make_future_dataframe(periods = 1460)
forecast = m.predict(future)


=======
import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt
from prophet import Prophet


# laoding the data
chicago_df_1 = pd.read_csv('dataset/Chicago_Crimes_2001_to_2004.csv',  on_bad_lines="skip" )
chicago_df_2 = pd.read_csv('dataset/Chicago_Crimes_2005_to_2007.csv',  on_bad_lines="skip" )
chicago_df_3 = pd.read_csv('dataset/Chicago_Crimes_2008_to_2011.csv',  on_bad_lines="skip")
chicago_df_4 = pd.read_csv('dataset/Chicago_Crimes_2012_to_2017.csv',  on_bad_lines="skip")

# concatinating the datasets into one dataset
chicago_df = pd.concat([chicago_df_1, chicago_df_2, chicago_df_3, chicago_df_4])

# dropping the unnecessary columns 
chicago_df.drop(['Unnamed: 0', 'Case Number', 'ID', 'IUCR', 'X Coordinate', 'Y Coordinate', 'Updated On', 'Year', 'FBI Code', 'Beat', 'Ward', 'Community Area', 'Location', 'District', 'Latitude', 'Longitude'], inplace = True, axis = 1)

# formatting the date of the crimes 
chicago_df.Date = pd.to_datetime(chicago_df.Date, format = '%m/%d/%Y %I:%M:%S %p')

chicago_df.index = pd.DatetimeIndex(chicago_df.Date)

# preparing the data
## resetting the index of the month  
chicago_prophet = chicago_df.resample('ME').size().reset_index()

## identifying the columns with appropriate names
chicago_prophet.columns = ['Date' , 'Crime count']

## renaming the columns 
chicago_prophet_df = chicago_prophet.rename(columns = {'Date' : 'ds' , 'Crime count' : 'y'})

# making prediction
## instantiating the prophet class
m = Prophet()
m.fit(chicago_prophet_df)

## predicting the future values of the next 4 years 
future = m.make_future_dataframe(periods = 1460)
forecast = m.predict(future)


>>>>>>> 97f9efaa5622b08fd11c91795b1748566899b038
figure = m.plot(forecast , xlabel = 'Date', ylabel = 'Crime count')