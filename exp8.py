import nltk
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.manifold import TSNE


# ==========================================
# 1. Get Customer Reviews
# ==========================================

reviews = []

n = int(input("Enter number of reviews: "))

for i in range(n):
    review = input(f"Enter review {i + 1}: ")
    reviews.append(review)


# ==========================================
# 2. Convert Reviews into Word Count Matrix
# ==========================================

vectorizer = CountVectorizer(stop_words="english")

X = vectorizer.fit_transform(reviews)


# ==========================================
# 3. Apply LDA Topic Modeling
# ==========================================

lda = LatentDirichletAllocation(
    n_components=2,
    random_state=42
)

lda.fit(X)


# ==========================================
# 4. Display Topics
# ==========================================

words = vectorizer.get_feature_names_out()

print("\nTopics:")
print("=" * 40)

for i, topic in enumerate(lda.components_):

    print("\nTopic", i + 1)

    top_words = topic.argsort()[-5:][::-1]

    for j in top_words:
        print(words[j])


# ==========================================
# 5. Convert Data to Dense Matrix
# ==========================================

X_dense = X.toarray()


# ==========================================
# 6. Apply t-SNE
# ==========================================

# Perplexity must be smaller than the number of reviews
perplexity_value = min(2, n - 1)

tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=perplexity_value
)

X_tsne = tsne.fit_transform(X_dense)


# ==========================================
# 7. Display t-SNE Coordinates
# ==========================================

print("\nt-SNE Coordinates:")
print("=" * 40)

for i, point in enumerate(X_tsne):

    print(
        "Review",
        i + 1,
        ":",
        point
    )


# ==========================================
# 8. Plot t-SNE Visualization
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1]
)


# Add Review Labels

for i in range(len(reviews)):

    plt.text(
        X_tsne[i, 0],
        X_tsne[i, 1],
        "R" + str(i + 1)
    )


plt.title("t-SNE Visualization of Customer Reviews")

plt.xlabel("Dimension 1")

plt.ylabel("Dimension 2")

plt.show()