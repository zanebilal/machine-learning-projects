import pandas as pd
import numpy as np
import matplotlib.pyplot as pls
import seaborn as sns

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import classification_report , confusion_matrix


spam_df  = pd.read_csv('dataset/sms_spam.csv')

## grouping the spam and ham sms in one df for each type
spam_sms = spam_df[ spam_df['type'] == 'spam' ]
ham_sms = spam_df[ spam_df['type'] == 'ham' ]

## mapping the type values to label
label = spam_df['type'].map({'ham': 0, 'spam': 1}).values

# transforming our text messages to numbers using countvectorizer
victorizer = CountVectorizer()
spam_ham_countVectorizer = victorizer.fit_transform(spam_df['text'])

## splitting the data into train , test dataset
X_train , X_test , y_train , y_test = train_test_split(spam_ham_countVectorizer , label, test_size = 0.2)


## training the model
NB_model = MultinomialNB()
NB_model.fit(X_train , y_train)


y_test_predicted = NB_model.predict(X_test)

print(classification_report(y_test, y_test_predicted))