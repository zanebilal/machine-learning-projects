import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt

import string
import nltk
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.metrics import classification_report 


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


# splitting the data to training ans testing
from sklearn.model_selection import train_test_split

X = yelp_countvectorizer
y = yelp_df_1_5['stars'].values
X_train , X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)

# training the model
from sklearn.naive_bayes import MultinomialNB

NB_model = MultinomialNB()
NB_model.fit(X_train , y_train)

## evaluating the model on the test data
y_test_predicted = NB_model.predict(X_test)

### printing the report of how the model learn 
print(classification_report(y_test, y_test_predicted))