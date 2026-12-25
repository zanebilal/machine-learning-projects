import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt

yelp_review_df = pd.read_csv("./dataset/yelp.csv")

yelp_review_df['review_length'] = yelp_review_df['text'].apply(len) 