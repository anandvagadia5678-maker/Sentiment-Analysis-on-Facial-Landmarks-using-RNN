import requests
import random
import tkinter as tk
from PIL import Image, ImageTk
import requests
from io import BytesIO


# Replace with your own TMDb API key
API_KEY = "5073e8f5d8bc6a902c11de5180b4992a"

# Get the list of genres from TMDb
def get_genres():
    url = f'https://api.themoviedb.org/3/genre/movie/list?api_key={API_KEY}&language=en-US'
    response = requests.get(url)
    genres = response.json().get('genres', [])
    return {genre['name'].lower(): genre['id'] for genre in genres}

# Get movies for a specific genre ID
def get_movies_by_genre(genre_id, page=1):
    url = f'https://api.themoviedb.org/3/discover/movie?api_key={API_KEY}&with_genres={genre_id}&page={page}'
    response = requests.get(url)
    return response.json().get('results', [])

def display_movies_win(movies):
    window = tk.Tk()
    window.title("Movies Based on Mood")

    label = tk.Label(window, text="Movies in the mood:", font=("Helvetica", 16))
    label.pack(pady=10)

    images = []  # Keep a reference to image objects

    for movie in movies:
        frame = tk.Frame(window)
        frame.pack(pady=5)

        # Get image URL
        poster_path = movie.get('poster_path')
        if poster_path:
            image_url = f"https://image.tmdb.org/t/p/w200{poster_path}"
            try:
                response = requests.get(image_url)
                img_data = response.content
                img = Image.open(BytesIO(img_data)).resize((100, 150))  # Resize to thumbnail
                photo = ImageTk.PhotoImage(img)
                images.append(photo)  # Store a reference

                img_label = tk.Label(frame, image=photo)
                img_label.pack(side="left", padx=10)
            except Exception as e:
                print(f"Image error: {e}")
        else:
            img_label = tk.Label(frame, text="[No Image]")
            img_label.pack(side="left", padx=10)

        title = movie.get('title', 'Unknown Title')
        release = movie.get('release_date', 'Unknown')
        text_label = tk.Label(frame, text=f"{title} ({release})", font=("Helvetica", 12), justify="left")
        text_label.pack(side="left")

    window.mainloop()

# Main function
def display_movies(genre):
    genre_input = genre.lower()
    genre_dict = get_genres()

    if genre_input not in genre_dict:
        print("Genre not found. Please try again.")
        return

    genre_id = genre_dict[genre_input]

    # Grab a random page (TMDb has multiple pages of results per genre)
    random_page = random.randint(1, 5)
    movies = get_movies_by_genre(genre_id, page=random_page)

    if not movies:
        print("No movies found for this genre.")
        return

    # Pick 5 random movies
    selected_movies = random.sample(movies, min(5, len(movies)))

    display_movies_win(selected_movies)

    print(f"\n🎬 Movies in the '{genre_input.title()}' genre:\n")
    for movie in selected_movies:
        print(f"- {movie['title']} ({movie.get('release_date', 'Unknown')})")

if __name__ == "__main__":
    display_movies(input().lower())
