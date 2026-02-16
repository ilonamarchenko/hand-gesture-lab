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

FIST = 0
PALM = 1

SEEDS = [
    ((5.8, 8.2), FIST),
    ((6.3, 7.4), FIST),
    ((6.7, 8.4), FIST),
    ((15.0, 9.1), PALM),
    ((14.3, 8.7), PALM),
    ((15.4, 9.5), PALM),
]

def l2(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.sqrt(dx*dx + dy*dy)

def knn_vote(x, train_x, train_y, k):
    dist = [(l2(x, train_x[i]), train_y[i]) for i in range(len(train_x))]
    dist.sort(key=lambda t: t[0])
    top = dist[:k]
    c0 = 0
    c1 = 0
    for _, y in top:
        if y == FIST:
            c0 += 1
        else:
            c1 += 1
    if c0 == c1:
        return top[0][1]
    return FIST if c0 > c1 else PALM

def classify_all(data, seeds, k):
    train_x = [p for p, _ in seeds]
    train_y = [y for _, y in seeds]
    return [knn_vote(x, train_x, train_y, k) for x in data]

def mean_xy(points):
    if not points:
        return (0.0, 0.0)
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))

def main():
    k = 5
    labels = classify_all(DATA, SEEDS, k)

    group0 = [DATA[i] for i in range(len(DATA)) if labels[i] == FIST]
    group1 = [DATA[i] for i in range(len(DATA)) if labels[i] == PALM]

    m0 = mean_xy(group0)
    m1 = mean_xy(group1)

    print("k-NN binary split results")
    print("Total samples:", len(DATA))
    print("Class 0 (Fist)  :", len(group0), "mean(H,W)=", f"({m0[0]:.2f}, {m0[1]:.2f})")
    print("Class 1 (Palm)  :", len(group1), "mean(H,W)=", f"({m1[0]:.2f}, {m1[1]:.2f})")

    print("\nConclusions (Victory sign as a 3rd class)")
    print("1) With only (height, width), 'palm' and 'victory' can look very similar in the feature space.")
    print("2) These features do not encode finger count or finger configuration, so class overlap increases.")
    print("3) As overlap grows, k-NN becomes sensitive to k and to boundary samples, so misclassification rises.")

if __name__ == "__main__":
    main()

