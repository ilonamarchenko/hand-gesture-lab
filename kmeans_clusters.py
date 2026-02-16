import math

DATA = [
    (6.1, 7.9), (5.8, 8.2), (6.5, 7.5), (6.3, 8.0), (5.9, 7.8),
    (6.7, 8.4), (6.2, 7.6), (5.7, 8.1), (6.4, 7.9), (6.0, 8.3),
    (6.6, 7.7), (5.6, 8.0), (6.3, 7.4), (6.1, 8.5), (5.9, 7.6),
    (14.2, 8.8), (15.0, 9.1), (14.7, 8.5), (15.3, 9.3), (14.9, 8.7),
    (15.5, 9.0), (14.4, 8.9), (15.2, 9.4), (14.8, 8.6), (15.1, 9.2),
    (14.6, 8.8), (15.4, 9.5), (14.3, 8.7), (15.6, 9.1), (14.5, 8.9),
    (10.8, 8.9), (11.2, 9.0), (10.5, 8.7), (11.0, 9.2), (10.9, 8.8)
]

def l2(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.sqrt(dx*dx + dy*dy)

def mean(points):
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))

def init_centers(data, k):
    n = len(data)
    idx = []
    for i in range(k):
        idx.append((i * (n - 1)) // max(1, (k - 1)))
    centers = []
    used = set()
    for j in idx:
        if j not in used:
            centers.append(data[j])
            used.add(j)
    while len(centers) < k:
        for p in data:
            if p not in centers:
                centers.append(p)
                if len(centers) == k:
                    break
    return centers

def assign(data, centers):
    labels = []
    for p in data:
        best_i = 0
        best_d = l2(p, centers[0])
        for i in range(1, len(centers)):
            d = l2(p, centers[i])
            if d < best_d:
                best_d = d
                best_i = i
        labels.append(best_i)
    return labels

def recompute(data, labels, k, old_centers):
    clusters = [[] for _ in range(k)]
    for i in range(len(data)):
        clusters[labels[i]].append(data[i])
    centers = []
    for i in range(k):
        if clusters[i]:
            centers.append(mean(clusters[i]))
        else:
            centers.append(old_centers[i])
    return clusters, centers

def inertia(data, labels, centers):
    s = 0.0
    for i in range(len(data)):
        c = centers[labels[i]]
        dx = data[i][0] - c[0]
        dy = data[i][1] - c[1]
        s += dx*dx + dy*dy
    return s

def kmeans(data, k, max_iter=100, eps=1e-6):
    centers = init_centers(data, k)
    prev = None
    for _ in range(max_iter):
        labels = assign(data, centers)
        clusters, new_centers = recompute(data, labels, k, centers)
        shift = 0.0
        for i in range(k):
            shift += l2(centers[i], new_centers[i])
        centers = new_centers
        if prev == labels or shift < eps:
            break
        prev = labels
    return labels, centers, inertia(data, labels, centers)

def main():
    for k in (2, 3, 5):
        labels, centers, sse = kmeans(DATA, k)
        sizes = [0] * k
        for t in labels:
            sizes[t] += 1

        print("\nK-means result: k =", k)
        print("Inertia (SSE):", f"{sse:.4f}")
        for i in range(k):
            print(f"Center {i}: ({centers[i][0]:.3f}, {centers[i][1]:.3f}) size={sizes[i]}")

    print("\nConclusions")
    print("1) k=2 typically separates low-height and high-height samples into two major groups.")
    print("2) k=3 may form an additional intermediate cluster for borderline samples.")
    print("3) k=5 often over-splits the data, creating smaller clusters that may not represent meaningful gestures.")

if __name__ == "__main__":
    main()
