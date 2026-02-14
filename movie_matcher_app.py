import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Setup ---
st.set_page_config(page_title="Movie Matcher", page_icon="🍿")

# --- Load Dataset ---
@st.cache_data
def get_data():
    """Load the movie dataset with error handling"""
    try:
        df = pd.read_csv('imdb_movies.csv')
        
        # Validate required columns exist
        if 'title' not in df.columns or 'genre' not in df.columns:
            st.error("CSV must contain 'title' and 'genre' columns")
            st.stop()
        
        # Remove any rows with missing values
        df = df.dropna(subset=['title', 'genre'])
        
        return df
    except FileNotFoundError:
        st.error("❌ Error: 'imdb_movies.csv' file not found. Please upload the dataset.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        st.stop()

df = get_data()

# --- Recommendation Engine ---
def recommend_movies(movie_name, top_n=3):
    """
    Recommend movies based on genre similarity
    
    Args:
        movie_name: Title of the movie to find recommendations for
        top_n: Number of recommendations to return
        
    Returns:
        List of recommended movie titles
    """
    try:
        # Vectorizing the genres
        cv = CountVectorizer(stop_words='english')
        vectors = cv.fit_transform(df['genre']).toarray()
        
        # Calculating the similarity matrix
        similarity = cosine_similarity(vectors)
        
        # Finding the index of the selected movie
        movie_matches = df[df['title'] == movie_name]
        
        if movie_matches.empty:
            return []
        
        movie_index = movie_matches.index[0]
        
        # Sorting similarity scores
        distances = sorted(
            list(enumerate(similarity[movie_index])), 
            reverse=True, 
            key=lambda x: x[1]
        )
        
        # Returning top N (skipping the first one as it's the same movie)
        recommendations = []
        for i in distances[1:top_n+1]:
            if i[0] < len(df):  # Ensure index is valid
                recommendations.append(df.iloc[i[0]].title)
        
        return recommendations
        
    except Exception as e:
        st.error(f"Error generating recommendations: {str(e)}")
        return []

# --- UI Layout ---
st.title("🍿 AI Movie Suggestor")
st.markdown("Enter a movie you've watched, and I'll find similar ones using **NLP & Cosine Similarity**.")
st.markdown(f"*Dataset contains {len(df)} movies*")

# Search and Select Movie
selected_movie = st.selectbox(
    "Search for a movie:", 
    options=sorted(df['title'].values),
    help="Start typing to search for a movie"
)

# Display selected movie info
if selected_movie:
    movie_info = df[df['title'] == selected_movie].iloc[0]
    st.info(f"**Selected:** {selected_movie} | **Genre:** {movie_info['genre']}")

# Recommendation Button
if st.button("🎬 Get Recommendations", type="primary"):
    with st.spinner("Finding similar movies..."):
        results = recommend_movies(selected_movie, top_n=3)
    
    if results:
        st.write("### 🎯 You might also like:")
        
        # Display in columns if we have 3 recommendations
        if len(results) >= 3:
            col1, col2, col3 = st.columns(3)
            cols = [col1, col2, col3]
            
            for idx, movie in enumerate(results[:3]):
                movie_genre = df[df['title'] == movie].iloc[0]['genre']
                with cols[idx]:
                    st.success(f"**{movie}**")
                    st.caption(f"Genre: {movie_genre}")
        else:
            # Display in single column if fewer recommendations
            for movie in results:
                movie_genre = df[df['title'] == movie].iloc[0]['genre']
                st.success(f"**{movie}** | Genre: {movie_genre}")
    else:
        st.warning("⚠️ Sorry, couldn't find similar movies. Try another selection!")

# --- Footer ---
st.markdown("---")
st.markdown("*Powered by Machine Learning & Natural Language Processing*")
