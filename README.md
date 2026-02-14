# 🍿 Movie Matcher - AI Movie Recommendation App

A Streamlit web application that recommends movies based on genre similarity using Natural Language Processing and Cosine Similarity.

## Features

- 🎬 100+ movie database from IMDB
- 🤖 Machine Learning-powered recommendations
- 🎯 Genre-based similarity matching
- 💫 Clean and intuitive UI
- ⚡ Real-time recommendations

## Installation

### Local Setup

1. **Install Python** (3.8 or higher)

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```bash
   streamlit run movie_matcher_app.py
   ```

4. **Open your browser** to `http://localhost:8501`

## Deployment to Streamlit Cloud

### Step 1: Prepare Your Files
Ensure you have these files in your directory:
- `movie_matcher_app.py` (main app)
- `imdb_movies.csv` (dataset)
- `requirements.txt` (dependencies)

### Step 2: Push to GitHub
1. Create a new repository on GitHub
2. Push your files:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
   git push -u origin main
   ```

### Step 3: Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click "New app"
4. Select your repository
5. Set the main file path: `movie_matcher_app.py`
6. Click "Deploy"

Your app will be live in a few minutes! 🎉

## How It Works

1. **Vectorization**: Converts movie genres into numerical vectors using `CountVectorizer`
2. **Similarity Calculation**: Computes cosine similarity between all movies
3. **Recommendation**: Returns the top 3 most similar movies based on genre

## Tech Stack

- **Streamlit**: Web framework
- **Pandas**: Data manipulation
- **scikit-learn**: Machine learning (vectorization & similarity)

## Dataset Structure

The `imdb_movies.csv` contains:
- `title`: Movie name
- `genre`: Movie genres (space-separated)
- `year`: Release year
- `rating`: IMDB rating

## Customization

### Add More Movies
Edit `imdb_movies.csv` and add rows with the required columns.

### Change Number of Recommendations
Modify the `top_n` parameter in `recommend_movies()`:
```python
results = recommend_movies(selected_movie, top_n=5)  # Show 5 recommendations
```

### Use Different Features
Change the recommendation basis from `genre` to other columns:
```python
vectors = cv.fit_transform(df['your_column']).toarray()
```

## Troubleshooting

### CSV Not Found Error
- Ensure `imdb_movies.csv` is in the same directory as `movie_matcher_app.py`

### Module Not Found Error
- Run `pip install -r requirements.txt`

### Port Already in Use
- Use a different port: `streamlit run movie_matcher_app.py --server.port 8502`

## Future Enhancements

- [ ] Add movie posters using TMDB API
- [ ] Include user ratings
- [ ] Multiple filtering options (year, rating, etc.)
- [ ] Collaborative filtering
- [ ] Save favorite movies

## License

MIT License - Feel free to use and modify!

---

Made with ❤️ using Streamlit
