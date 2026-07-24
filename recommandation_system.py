"""
AI Recommendation System (Preference-Based) — Tkinter GUI Version
--------------------------------------------------------------------
A content-based recommendation engine with a graphical interface.
The user selects genres/interests using checkboxes, and the system
displays ranked movie recommendations using cosine similarity.

Key Requirements covered:
  1. Take user input (choices/interests)   -> Tkinter checkboxes
  2. Match preferences using similarity    -> cosine similarity (TF/BoW vectors)
  3. Display recommended items             -> results shown in the GUI window
"""

import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------
# 1. Movie catalog (item, genres/tags)
# --------------------------------------------------------------------
movies = [
    {"title": "Galactic Wars",         "genres": "action sci-fi adventure"},
    {"title": "The Last Laugh",        "genres": "comedy romance"},
    {"title": "Silent Hollow",         "genres": "horror thriller mystery"},
    {"title": "Code Breakers",         "genres": "thriller drama technology"},
    {"title": "Heartstrings",          "genres": "romance drama"},
    {"title": "Robo Uprising",         "genres": "sci-fi action technology"},
    {"title": "Laugh Out Loud",        "genres": "comedy family"},
    {"title": "Deep Space Chronicles", "genres": "sci-fi adventure drama"},
    {"title": "Midnight Screams",      "genres": "horror thriller"},
    {"title": "Kingdom of Ashes",      "genres": "fantasy action adventure"},
    {"title": "The Detective's Diary", "genres": "mystery thriller drama"},
    {"title": "Family Ties",           "genres": "family comedy drama"},
    {"title": "Cyber Nexus",           "genres": "sci-fi technology thriller"},
    {"title": "Love in Autumn",        "genres": "romance comedy"},
    {"title": "Enchanted Realms",      "genres": "fantasy adventure family"},
]

df = pd.DataFrame(movies)

# --------------------------------------------------------------------
# 2. Build genre vectors for all movies (bag-of-words style)
# --------------------------------------------------------------------
vectorizer = CountVectorizer(token_pattern=r"[a-zA-Z]+")
movie_vectors = vectorizer.fit_transform(df["genres"])
ALL_GENRES = sorted(vectorizer.get_feature_names_out())


def get_recommendations(user_interests, top_n=5):
    """Return the top_n best-matching movies ranked by cosine similarity."""
    user_text = " ".join(user_interests).lower()
    user_vector = vectorizer.transform([user_text])

    scores = cosine_similarity(user_vector, movie_vectors).flatten()

    results = df.copy()
    results["match_score"] = scores
    results = results[results["match_score"] > 0]
    results = results.sort_values("match_score", ascending=False)

    return results.head(top_n)


# --------------------------------------------------------------------
# 3. Tkinter GUI
# --------------------------------------------------------------------
class RecommenderApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Movie Recommendation System")
        self.geometry("560x620")
        self.resizable(False, False)
        self.configure(bg="#f4f6f8")

        self.genre_vars = {}  # genre -> BooleanVar

        self._build_widgets()

    def _build_widgets(self):
        # ---- Header ----
        header = tk.Frame(self, bg="#1B3A5C", height=70)
        header.pack(fill="x")
        tk.Label(
            header, text="AI Recommendation System", bg="#1B3A5C", fg="white",
            font=("Segoe UI", 16, "bold")
        ).pack(pady=12)

        # ---- Instructions ----
        tk.Label(
            self, text="Select your favorite genres/interests:",
            bg="#f4f6f8", font=("Segoe UI", 11, "bold")
        ).pack(pady=(14, 6), anchor="w", padx=16)

        # ---- Genre checkboxes (grid layout) ----
        genre_frame = tk.Frame(self, bg="#f4f6f8")
        genre_frame.pack(padx=16, anchor="w")

        cols = 3
        for i, genre in enumerate(ALL_GENRES):
            var = tk.BooleanVar()
            self.genre_vars[genre] = var
            chk = tk.Checkbutton(
                genre_frame, text=genre.capitalize(), variable=var,
                bg="#f4f6f8", font=("Segoe UI", 10), anchor="w"
            )
            chk.grid(row=i // cols, column=i % cols, sticky="w", padx=6, pady=3)

        # ---- Recommend button ----
        tk.Button(
            self, text="Get Recommendations", command=self.recommend,
            bg="#2E6DA4", fg="white", font=("Segoe UI", 11, "bold"),
            relief="flat", padx=10, pady=8, cursor="hand2"
        ).pack(pady=16)

        # ---- Results area ----
        tk.Label(
            self, text="Recommended for you:", bg="#f4f6f8",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w", padx=16)

        results_frame = tk.Frame(self, bg="white", bd=1, relief="solid")
        results_frame.pack(padx=16, pady=(6, 16), fill="both", expand=True)

        self.results_box = tk.Text(
            results_frame, wrap="word", font=("Consolas", 10),
            bg="white", relief="flat", padx=10, pady=10, state="disabled"
        )
        self.results_box.pack(fill="both", expand=True)

    def recommend(self):
        selected = [g for g, var in self.genre_vars.items() if var.get()]

        if not selected:
            messagebox.showwarning(
                "No selection", "Please select at least one genre/interest."
            )
            return

        recs = get_recommendations(selected)

        self.results_box.config(state="normal")
        self.results_box.delete("1.0", tk.END)

        header = f"Based on: {', '.join(g.capitalize() for g in selected)}\n"
        header += "-" * 50 + "\n"
        self.results_box.insert(tk.END, header)

        if recs.empty:
            self.results_box.insert(tk.END, "No close matches found. Try different genres.\n")
        else:
            for i, (_, row) in enumerate(recs.iterrows(), start=1):
                pct = row["match_score"] * 100
                line = f"{i}. {row['title']:<20} ({row['genres']})  —  {pct:.0f}% match\n"
                self.results_box.insert(tk.END, line)

        self.results_box.config(state="disabled")


if __name__ == "__main__":
    app = RecommenderApp()
    app.mainloop()