import pandas as pd
import numpy as np
import matplotlib.pyplot as pls
import seaborn as sns

spam_df  = pd.read_csv('dataset/sms_spam.csv')

## grouping the spam and ham sms in one df for each type
spam_sms = spam_df[ spam_df['type'] == 'spam' ]
ham_sms = spam_df[ spam_df['type'] == 'ham' ]