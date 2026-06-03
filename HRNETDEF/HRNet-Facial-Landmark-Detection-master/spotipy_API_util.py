import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import tkinter as tk
import random
from PIL import Image, ImageTk
import requests
from io import BytesIO

# Spotify API Credentials (replace with your own)
CLIENT_ID = 'b5cfd2a620bd43f78cbd14524c13be47'
CLIENT_SECRET = 'b040117bbc834d319e66ae888f8ac1a0'

# Initialize Spotipy with client credentials
client_credentials_manager = SpotifyClientCredentials(client_id=CLIENT_ID, client_secret=CLIENT_SECRET)
sp = spotipy.Spotify(client_credentials_manager=client_credentials_manager)

def search_songs_by_genre(genre):
    # Search for genre-specific playlists first
    results = sp.search(q=genre, limit=10, type='playlist')
    playlist_items = results['playlists']['items']

    # Filter out None items and get up to `limit` playlist IDs
    playlist_ids = [pl['id'] for pl in playlist_items if pl is not None][:5]
    songs = []

    for playlist_id in playlist_ids:
        playlist_tracks = sp.playlist_tracks(playlist_id)
        for item in playlist_tracks['items']:
            track = item.get('track')
            if not track or not track.get('album'):
                continue
            images = track['album'].get('images', [])
            if images:
                image_url = images[0]['url']
            else:
                image_url = None

            songs.append({
                'name': track['name'],
                'image_url': image_url
            })

    # Pick 5 random songs from the list
    return random.sample(songs, min(5, len(songs)))

def display_songs(genres):

    songs = search_songs_by_genre(genres)
    # Create a tkinter window to display songs
    window = tk.Tk()
    window.title("Songs Based on Genre")

    label = tk.Label(window, text="Songs in the genre:", font=("Helvetica", 16))
    label.pack(pady=10)

    # Container for images to prevent garbage collection
    images = []

    # Add songs with thumbnails
    for song in songs:
        frame = tk.Frame(window)
        frame.pack(pady=5)

        # Fetch and prepare image
        response = requests.get(song['image_url'])
        img_data = response.content
        img = Image.open(BytesIO(img_data))
        img = img.resize((64, 64))  # Resize to thumbnail
        photo = ImageTk.PhotoImage(img)

        # Store reference
        images.append(photo)

        # Create widgets
        img_label = tk.Label(frame, image=photo)
        img_label.pack(side="left", padx=10)

        text_label = tk.Label(frame, text=song['name'], font=("Helvetica", 12))
        text_label.pack(side="left")

    window.mainloop()

def main():
    # Input genre string
    genre = input("Enter a genre (e.g., pop, rock, jazz, etc.): ").lower()

    # Get songs based on genre
    songs = search_songs_by_genre(genre)
    
    if songs:
        display_songs(songs)
    else:
        print("No songs found for the given genre.")

if __name__ == "__main__":
    main()