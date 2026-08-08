from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


# ==========================================
# 1. Get Social Media Posts
# ==========================================

posts = []

n = int(input("Enter number of posts: "))

for i in range(n):
    post = input("Enter post: ")
    posts.append(post)


# ==========================================
# 2. Number of Clusters
# ==========================================

k = int(input("Enter number of clusters: "))


# ==========================================
# 3. Convert Text into TF-IDF Features
# ==========================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(posts)


# ==========================================
# 4. Apply K-Means Clustering
# ==========================================

model = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

model.fit(X)


# ==========================================
# 5. Get Cluster Labels
# ==========================================

labels = model.labels_


# ==========================================
# 6. Display Cluster Results
# ==========================================

print("\nCluster Results:")
print("=" * 50)

for i in range(len(posts)):

    print("Post:", posts[i])
    print("Cluster:", labels[i])
    print()


# ==========================================
# 7. Display Important Keywords
# ==========================================

terms = vectorizer.get_feature_names_out()

print("Important Keywords:")
print("=" * 50)

for i in range(k):

    center = model.cluster_centers_[i]

    # Get indices of top 5 keywords
    top = center.argsort()[-5:][::-1]

    print("\nCluster", i)

    for j in top:
        print(terms[j])


# ==========================================
# 8. Marketing Insights
# ==========================================

print("\nMarketing Insight:")
print("-" * 50)

print("Similar customer opinions are grouped together.")
print("Clusters help identify product trends and issues.")