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