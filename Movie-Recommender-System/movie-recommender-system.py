import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns


movie_titles_df = pd.read_csv('./dataset/ml-100k/u.item', sep='|', 
    encoding='latin-1', 
    header=None,
    usecols=[0, 1],
    names=['item_id', 'title']
    )

movie_rating_df = pd.read_csv('./dataset/ml-100k/u.data' , sep = '\t', names = ['user_id', 'item_id' , 'rating', 'timestamp'])  

movie_rating_df.drop(['timestamp'] , axis = 1, inplace = True )

movies_df = pd.merge(movie_rating_df , movie_titles_df, on = 'item_id')

movie_rating_mean_df = movies_df.groupby('title')['rating'].describe()['mean']

movie_rating_count_df = movies_df.groupby('title')['rating'].describe()['count']

movie_rating_mean_count_df = pd.concat([movie_rating_count_df , movie_rating_mean_df], axis = 1).reset_index()

## Creating an Item-Based collaborative filter on one single movie
userId_movieTitle_matrix = movies_df.pivot_table(index = 'user_id' , columns = 'title' , values = 'rating')

titanic  = userId_movieTitle_matrix['Titanic (1997)']

## obtaining the correlation of the titanic movie with the other movies 
titanic_correlations = pd.DataFrame(userId_movieTitle_matrix.corrwith(titanic) ,columns = ['correlation'])


## Creating an Item-Based collaborative filter on all  movies (how each movie correlate with other movies)
movie_correlations = userId_movieTitle_matrix.corr(method = 'pearson' , min_periods = 80)

## testing the system based on my ratings ( what the system will suggest to me based on movies i rated)

my_ratings = pd.DataFrame({
    "movie_name": ['Titanic (1997)', 'Star Wars (1977)'],
    "Ratings": [5, 1]
})

similar_movies_list = pd.Series()

for i in range(0, 2):
    similar_movie = movie_correlations[my_ratings['movie_name'][i]].dropna()
    similar_movie = similar_movie.map(lambda x: x* my_ratings ['Ratings'][i])
    similar_movies_list = pd.concat([similar_movies_list, similar_movie])


similar_movies_list.sort_values(inplace = True, ascending= False)
print(similar_movies_list.head(10))