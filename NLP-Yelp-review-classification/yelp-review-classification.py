import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt

import string
import nltk
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import CountVectorizer


## downloading the stop words
nltk.download('stopwords')

## pipeline for cleaning the text review
def clean_message(message):
    text_punc_removed = [ char for char in message if char not in string.punctuation ]
    text_punc_removed_join = ''.join(text_punc_removed)
    text_cleaned = [ word for word in text_punc_removed_join.split() if word.lower() not in stopwords.words('english') ]

    return text_cleaned


yelp_review_df = pd.read_csv("./dataset/yelp.csv")

yelp_review_df['review_length'] = yelp_review_df['text'].apply(len) 

 
## concatenating the rows of 1 and 5 stars in one df
yelp_df_1 = yelp_review_df[ yelp_review_df['stars'] == 1 ]
yelp_df_5 = yelp_review_df[ yelp_review_df['stars'] == 5 ]

yelp_df_1_5 = pd.concat([yelp_df_1 , yelp_df_5])





# cleaning and transforming the data to numbers using countvectorizer 

vectorizer = CountVectorizer( analyzer = clean_message)
yelp_countvectorizer = vectorizer.fit_transform(yelp_df_1_5['text'])
