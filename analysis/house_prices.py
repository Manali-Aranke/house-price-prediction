"""House prices in Ames, Iowa: a re-check of my 2022 notebook.

Run:    python analysis/house_prices.py [folder holding train.csv and test.csv]
Reads:  train.csv and test.csv of the Kaggle competition "House Prices: Advanced Regression
        Techniques". They are not in this repository: see data/README.md. Without a folder
        argument the script looks in data/. It also reads data/predictions-2022.csv.
Writes: outputs/*.csv, outputs/summary.md and outputs/chart.html, then runs the tests.

Standard library only. Least squares, lasso and gradient boosting are written out in full,
and follow the steps scikit-learn takes, so the 2022 figures can be reproduced without it.
"""
import csv
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# ---- the choices the 2022 notebook made ----
DROPPED = ["Id", "PoolQC", "MiscFeature", "Alley", "Fence"]
TEXT_FILL = {
    "FireplaceQu": "NotAvailable", "MasVnrType": "None", "Electrical": "SBrkr",
    "BsmtQual": "No_Bsmt", "BsmtCond": "No_Bsmt", "BsmtExposure": "No_Bsmt",
    "BsmtFinType1": "No_Bsmt", "BsmtFinType2": "No_Bsmt",
    "GarageType": "No_Grg", "GarageFinish": "No_Grg", "GarageQual": "No_Grg", "GarageCond": "No_Grg",
}
LOGGED = ["LotFrontage", "LotArea", "1stFlrSF", "GrLivArea"]   # and the sale price
HELD_BACK = 438          # 30% of 1,460, as test_size=0.3 gives
SEED = 0
LASSO_ALPHA = 0.005

# ---- what the 2022 notebook printed, kept here so the re-run can be checked against it ----
SAVED = {
    "first_held_back": [529, 491, 459, 279, 655],
    "selected": ["LotShape", "BldgType", "OverallQual", "YearRemodAdd", "BsmtQual", "BsmtExposure",
                 "BsmtFinType1", "HeatingQC", "CentralAir", "1stFlrSF", "GrLivArea", "BsmtFullBath",
                 "FullBath", "KitchenQual", "Fireplaces", "GarageType", "GarageFinish", "GarageCars",
                 "GarageArea", "PavedDrive", "SaleCondition"],
    "linear": {"r2": 0.8510130611118579, "mae": 0.1025108588794794, "rmse": 0.15172389729623428},
    "boosting": {"train_r2": 0.9378600481610934, "r2": 0.8897523807184908,
                 "fold_mean": 0.8504128315360309, "fold_min": 0.8172560247651727, "fold_max": 0.874832936972197},
    "xgboost": {"train_r2": 0.9999698015133999, "r2": 0.8757671697291926},
    "test_row_1": {"OverallQual": 0.444444, "YearRemodAdd": 0.183333, "1stFlrSF": 0.104309,
                   "FullBath": 0.25, "GarageCars": 0.2, "GarageArea": 0.490591},
}
# What the 2022 report called "accuracy".
REPORT = {"linear": 85, "boosting": 95, "xgboost": 99}

# ---- graded columns in their real order (the notebook sorted them by spelling) ----
GRADE = {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5, "No_Bsmt": 0, "No_Grg": 0, "NotAvailable": 0}
FINISH = {"No_Bsmt": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
ORDERED = {c: GRADE for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                              "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond"]}
ORDERED.update({
    "BsmtExposure": {"No_Bsmt": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": FINISH, "BsmtFinType2": FINISH,
    "GarageFinish": {"No_Grg": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope": {"Sev": 0, "Mod": 1, "Gtl": 2},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "CentralAir": {"N": 0, "Y": 1},
    "Street": {"Grvl": 0, "Pave": 1},
    "Utilities": {"ELO": 0, "NoSeWa": 1, "NoSewr": 2, "AllPub": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
})


# ---------------------------------------------------------------- small helpers

def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def most_common(values):
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    top = max(counts.values())
    return sorted(v for v, k in counts.items() if k == top)[0]


def correlation(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


def numpy_permutation(n, seed):
    """The order numpy's RandomState(seed).permutation(n) gives. scikit-learn's train_test_split
    holds back the first rows of it, so this repeats the 2022 split without numpy."""
    key = [seed & 0xFFFFFFFF]
    for pos in range(1, 624):
        key.append((1812433253 * (key[-1] ^ (key[-1] >> 30)) + pos) & 0xFFFFFFFF)
    rng = random.Random()
    rng.setstate((3, tuple(key) + (624,), None))
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        mask = i
        for shift in (1, 2, 4, 8, 16):
            mask |= mask >> shift
        while True:
            j = rng.getrandbits(32) & mask
            if j <= i:
                break
        order[i], order[j] = order[j], order[i]
    return order


# ---------------------------------------------------------------- preparing the columns

class Steps:
    """Fills, codes and 0-to-1 ranges learned from one set of rows, then applied to any rows.

    ordered=False codes text values by spelling, as the notebook did.
    ordered=True puts the graded columns in their real order.
    log=False leaves out the log of the four size columns, as the notebook did for the test file.
    """

    def __init__(self, rows, columns, numeric, ordered=False, log=True):
        self.columns, self.plan = columns, {}
        for c in columns:
            if c in numeric:
                known = [float(r[c]) for r in rows if r[c] != "NA"]
                f = math.log if (log and c in LOGGED) else float
                self.plan[c] = ("number", median(known), f, f(min(known)), f(max(known)))
            else:
                seen = [self._text(c, r) for r in rows]
                usual = most_common([v for v in seen if v is not None])
                seen = [usual if v is None else v for v in seen]
                codes = ORDERED[c] if (ordered and c in ORDERED) else {v: k for k, v in enumerate(sorted(set(seen)))}
                used = [codes[v] for v in seen]
                self.plan[c] = ("text", usual, codes, min(used), max(used))

    @staticmethod
    def _text(c, row):
        return TEXT_FILL.get(c) if row[c] == "NA" else row[c]

    def apply(self, rows):
        out = [[] for _ in rows]
        for c in self.columns:
            kind, fill, how, lo, hi = self.plan[c]
            span = (hi - lo) or 1.0
            for target, r in zip(out, rows):
                if kind == "number":
                    v = how(fill if r[c] == "NA" else float(r[c]))
                else:
                    v = self._text(c, r)
                    v = how[v if v in how else fill]
                target.append((v - lo) / span)
        return out


def pick(matrix, keep):
    return [[row[j] for j in keep] for row in matrix]


# ---------------------------------------------------------------- the three models

def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            if f:
                top, row = m[c], m[r]
                for k in range(c, n + 1):
                    row[k] -= f * top[k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


class Linear:
    """Ordinary least squares with an intercept."""

    def fit(self, X, y):
        n, p = len(X), len(X[0])
        cols = [[row[j] for row in X] for j in range(p)] + [[1.0] * n]
        a = [[sum(u * v for u, v in zip(ci, cj)) for cj in cols] for ci in cols]
        b = [sum(u * v for u, v in zip(ci, y)) for ci in cols]
        w = solve(a, b)
        self.weights, self.intercept = w[:-1], w[-1]
        return self

    def predict(self, X):
        return [self.intercept + sum(w * x for w, x in zip(self.weights, row)) for row in X]


def lasso_keeps(X, y, alpha, tol=1e-4, max_sweeps=1000):
    """Columns a lasso leaves with a weight: coordinate descent on (1/2n)|y - Xw|^2 + alpha|w|,
    stopped by the same duality-gap rule scikit-learn uses."""
    n, p = len(X), len(X[0])
    cols = []
    for j in range(p):
        col = [row[j] for row in X]
        mean = sum(col) / n
        cols.append([v - mean for v in col])
    ymean = sum(y) / n
    yc = [v - ymean for v in y]
    G = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(i, p):
            G[i][j] = G[j][i] = sum(u * v for u, v in zip(cols[i], cols[j]))
    q = [sum(u * v for u, v in zip(col, yc)) for col in cols]
    yy = sum(v * v for v in yc)
    penalty = alpha * n
    w, Gw = [0.0] * p, [0.0] * p
    for sweep in range(max_sweeps):
        biggest = change = 0.0
        for j in range(p):
            if G[j][j] == 0.0:
                continue
            old = w[j]
            pull = q[j] - Gw[j] + G[j][j] * old
            new = math.copysign(max(abs(pull) - penalty, 0.0), pull) / G[j][j]
            if new != old:
                for k in range(p):
                    Gw[k] += G[j][k] * (new - old)
                w[j] = new
            change = max(change, abs(new - old))
            biggest = max(biggest, abs(new))
        if biggest == 0.0 or change / biggest < tol or sweep == max_sweeps - 1:
            dual = max(abs(q[j] - Gw[j]) for j in range(p))
            wq = sum(a * b for a, b in zip(w, q))
            rr = yy - 2 * wq + sum(a * b for a, b in zip(w, Gw))
            scale = penalty / dual if dual > penalty else 1.0
            gap = (0.5 * rr * (1 + scale * scale) if dual > penalty else rr)
            gap += penalty * sum(abs(v) for v in w) - scale * (yy - wq)
            if gap < tol * yy:
                break
    return [j for j, v in enumerate(w) if abs(v) > 1e-5]


class Boosting:
    """Gradient boosting for squared error: 100 trees of depth 3 at a learning rate of 0.1,
    the defaults of scikit-learn's GradientBoostingRegressor."""

    def __init__(self, trees=100, depth=3, rate=0.1):
        self.trees, self.depth, self.rate = trees, depth, rate

    def fit(self, X, y):
        n, p = len(X), len(X[0])
        cols = [[row[j] for row in X] for j in range(p)]
        order = [sorted(range(n), key=col.__getitem__) for col in cols]
        self.start = sum(y) / n
        current = [self.start] * n
        self.forest, gain = [], [0.0] * p
        for _ in range(self.trees):
            left_over = [a - b for a, b in zip(y, current)]
            tree, leaf = self._grow(cols, order, left_over, gain)
            self.forest.append(tree)
            for i in range(n):
                current[i] += self.rate * tree[leaf[i]][3]
        total = sum(gain)
        self.importance = [g / total for g in gain]
        return self

    def _grow(self, cols, order, r, gain):
        # a node is [column, threshold, (left, right), value]; column None marks a leaf
        n = len(r)
        tree = [[None, None, None, sum(r) / n]]
        where, open_nodes = [0] * n, [0]
        for _ in range(self.depth):
            size = len(tree)
            count, total = [0] * size, [0.0] * size
            for i in range(n):
                count[where[i]] += 1
                total[where[i]] += r[i]
            splittable = [False] * size
            for node in open_nodes:
                splittable[node] = count[node] >= 2
            best = [(-math.inf, None, None)] * size
            for j, col in enumerate(cols):
                seen, seen_sum, last = [0] * size, [0.0] * size, [0.0] * size
                for i in order[j]:
                    node = where[i]
                    if not splittable[node]:
                        continue
                    v, nl = col[i], seen[node]
                    if nl and v > last[node] + 1e-7:
                        nr = count[node] - nl
                        diff = nr * seen_sum[node] - nl * (total[node] - seen_sum[node])
                        worth = diff * diff / (nl * nr)
                        if worth > best[node][0]:
                            best[node] = (worth, j, last[node] / 2 + v / 2)
                    seen[node] = nl + 1
                    seen_sum[node] += r[i]
                    last[node] = v
            split_now = {}
            for node in open_nodes:
                worth, j, threshold = best[node]
                if j is None:
                    continue
                split_now[node] = (j, threshold, len(tree), len(tree) + 1)
                tree[node][:3] = [j, threshold, (len(tree), len(tree) + 1)]
                tree += [[None, None, None, 0.0], [None, None, None, 0.0]]
                gain[j] += worth / count[node] / n
            if not split_now:
                break
            count, total = [0] * len(tree), [0.0] * len(tree)
            for i in range(n):
                if where[i] in split_now:
                    j, threshold, left, right = split_now[where[i]]
                    where[i] = left if cols[j][i] <= threshold else right
                count[where[i]] += 1
                total[where[i]] += r[i]
            open_nodes = []
            for j, threshold, left, right in split_now.values():
                for node in (left, right):
                    tree[node][3] = total[node] / count[node]
                    open_nodes.append(node)
        return tree, where

    def predict(self, X):
        out = []
        for row in X:
            value = self.start
            for tree in self.forest:
                node = tree[0]
                while node[0] is not None:
                    node = tree[node[2][0] if row[node[0]] <= node[1] else node[2][1]]
                value += self.rate * node[3]
            out.append(value)
        return out


# ---------------------------------------------------------------- scoring

def scores(actual, predicted):
    """R squared and errors on log price, plus the miss in money terms."""
    n = len(actual)
    err = [p - a for a, p in zip(actual, predicted)]
    mean = sum(actual) / n
    sse = sum(e * e for e in err)
    miss = [abs(math.exp(e) - 1) for e in err]          # share of the real price the estimate is off by
    return {
        "r2": 1 - sse / sum((a - mean) ** 2 for a in actual),
        "mae": sum(abs(e) for e in err) / n,
        "rmse": math.sqrt(sse / n),
        "typical_miss": 100 * median(miss),
        "within_10": 100 * sum(m <= 0.10 for m in miss) / n,
    }


def fold_scores(X, y, folds=5):
    """R squared on each of five consecutive blocks, the model fitted on the other four."""
    n = len(X)
    sizes = [n // folds + (1 if k < n % folds else 0) for k in range(folds)]
    out, start = [], 0
    for size in sizes:
        inside = range(start, start + size)
        rest = [i for i in range(n) if not start <= i < start + size]
        model = Boosting().fit([X[i] for i in rest], [y[i] for i in rest])
        out.append(scores([y[i] for i in inside], model.predict([X[i] for i in inside]))["r2"])
        start += size
    return out


def price_summary(prices):
    return {"median": median(prices), "under": sum(p < 100000 for p in prices), "n": len(prices)}


# ---------------------------------------------------------------- output

def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def bars(title, note, items, top):
    rows = "".join(
        '<div class="row%s"><span>%s</span><i><u style="width:%.1f%%"></u></i><b>%s</b><em>%s</em></div>'
        % (" on" if strong else "", label, 100 * value / top, shown, extra)
        for label, value, shown, extra, strong in items
    )
    return "<section><h2>%s</h2>%s<p class=\"n\">%s</p></section>" % (title, rows, note)


def chart(score_items, quality_items):
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>House prices: seen and unseen houses</title>
<style>
body{margin:0;padding:28px;background:#fbf8f1;color:#102f27;font:16px/1.45 system-ui,sans-serif}
h1{margin:0 0 4px;font-size:26px} p{margin:0 0 22px;max-width:860px}
.grid{display:grid;grid-template-columns:1.15fr 1fr;gap:22px}
section{background:#fff;border:1px solid #e2dccb;border-radius:12px;padding:18px 20px}
h2{margin:0 0 12px;font-size:18px}
.row{display:grid;grid-template-columns:170px 1fr 70px 92px;gap:10px;align-items:center;margin:8px 0;font-size:14px}
.row i{height:16px;border-radius:3px;background:#eef0e8}
.row u{display:block;height:100%%;border-radius:3px;background:#b9c8bc}
.row b{font-weight:600;text-align:right} .row em{font-style:normal;color:#4c5e56;font-size:13px}
.on span,.on b{font-weight:700} .on u{background:#185844}
.n{margin:14px 0 0;font-size:13px;color:#4c5e56}
small{display:block;margin-top:18px;color:#4c5e56}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
</style>
<h1>The 99%% was a score on houses the model had already seen</h1>
<p>1,460 house sales in Ames, Iowa. Each model learned from 1,022 of them and was then scored on the
438 it had not seen. The dark bars are the unseen houses.</p>
<div class="grid">%s%s</div>
<small>Data: Ames Housing, compiled by Dean De Cock, as issued for the Kaggle competition House Prices:
Advanced Regression Techniques. The data is not part of this repository.</small></html>""" % (
        bars("R squared: houses seen in training, and houses held back",
             "XGBoost figures are the ones saved in the 2022 notebook. The other four are re-run here.",
             score_items, 1.0),
        bars("Median sale price by overall quality rating",
             "The rating of material and finish, from 1 to 10. Dark bars: the three ratings that hold three in four houses.",
             quality_items, max(v for _, v, _, _, _ in quality_items)),
    )
    (OUT / "chart.html").write_text(html, encoding="utf-8")


def money(value):
    return "${:,.0f}".format(value)


# ---------------------------------------------------------------- the analysis

def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    if not (folder / "train.csv").exists() or not (folder / "test.csv").exists():
        print("train.csv and test.csv were not found in", folder)
        print("They are not part of this repository. data/README.md says where to get them.")
        sys.exit(2)
    OUT.mkdir(exist_ok=True)
    train, test = read(folder / "train.csv"), read(folder / "test.csv")
    old_file = [float(r["SalePrice"]) for r in read(ROOT / "data" / "predictions-2022.csv")]

    names = [c for c in train[0] if c not in DROPPED and c != "SalePrice"]
    numeric = {c for c in names if all(r[c] == "NA" or is_number(r[c]) for r in train)}
    price = [float(r["SalePrice"]) for r in train]
    y = [math.log(p) for p in price]

    order = numpy_permutation(len(train), SEED)
    held, fit = order[:HELD_BACK], order[HELD_BACK:]
    fit_rows, held_rows = [train[i] for i in fit], [train[i] for i in held]
    y_fit, y_held = [y[i] for i in fit], [y[i] for i in held]

    # 1. The notebook's steps, as written: fills, codes and ranges learned from all 1,460 rows.
    written = Steps(train, names, numeric)
    X = written.apply(train)
    X_fit, X_held = [X[i] for i in fit], [X[i] for i in held]
    keep = lasso_keeps(X_fit, y_fit, LASSO_ALPHA)
    chosen = [names[j] for j in keep]
    A_fit, A_held = pick(X_fit, keep), pick(X_held, keep)
    linear = Linear().fit(A_fit, y_fit)
    boost = Boosting().fit(A_fit, y_fit)
    lin_seen, lin_new = scores(y_fit, linear.predict(A_fit)), scores(y_held, linear.predict(A_held))
    boo_seen, boo_new = scores(y_fit, boost.predict(A_fit)), scores(y_held, boost.predict(A_held))
    folds = fold_scores(A_fit, y_fit)
    guess = math.log(median([price[i] for i in fit]))
    base = scores(y_held, [guess] * len(held))

    # 2. Clean steps: everything learned from the 1,022 training rows only.
    rerun = []
    for label, ordered in (("Learned from the 1,022 training rows only", False),
                           ("The same, with graded columns in their real order", True)):
        steps = Steps(fit_rows, names, numeric, ordered=ordered)
        C_fit, C_held = steps.apply(fit_rows), steps.apply(held_rows)
        kept = lasso_keeps(C_fit, y_fit, LASSO_ALPHA)
        lin = Linear().fit(pick(C_fit, kept), y_fit)
        boo = Boosting().fit(pick(C_fit, kept), y_fit)
        rerun.append((label, len(kept), scores(y_held, lin.predict(pick(C_held, kept))),
                      scores(y_held, boo.predict(pick(C_held, kept)))))
        if not ordered:
            every = Boosting().fit(C_fit, y_fit)
            all_columns = scores(y_held, every.predict(C_held))

    # 3. The test file. In 2022 it was prepared on its own and its size columns were not logged.
    def as_new_file(rows):
        return Steps(rows, chosen, numeric, log=False).apply(rows)

    test_2022_way = as_new_file(test)
    test_same_way = pick(written.apply(test), keep)
    remade = [math.exp(v) for v in boost.predict(test_2022_way)]
    mended = [math.exp(v) for v in boost.predict(test_same_way)]
    mended_linear = [math.exp(v) for v in linear.predict(test_same_way)]
    held_2022_way = as_new_file(held_rows)
    broken_boo = scores(y_held, boost.predict(held_2022_way))
    broken_lin = scores(y_held, linear.predict(held_2022_way))
    sold = price_summary(price)
    files = [("Sale prices in the training file", sold),
             ("2022 predictions file", price_summary(old_file)),
             ("Re-run, test file prepared the 2022 way", price_summary(remade)),
             ("Re-run, test file prepared like the training rows", price_summary(mended))]

    # 4. What goes with price.
    link = sorted(((correlation([float(r[c]) for r in train], price), c)
                   for c in numeric if all(r[c] != "NA" for r in train)), reverse=True)
    weight = sorted(zip(boost.importance, chosen), reverse=True)
    by_quality = []
    for grade in range(1, 11):
        group = [p for r, p in zip(train, price) if int(r["OverallQual"]) == grade]
        by_quality.append((grade, len(group), median(group)))

    # ---- tables ----
    write_csv("claims-and-scores.csv",
              ["model", "accuracy_in_the_2022_report", "r2_training_rows_saved_2022", "r2_held_back_saved_2022",
               "r2_training_rows_rerun", "r2_held_back_rerun"],
              [["Linear regression", "%d%%" % REPORT["linear"], "", "%.4f" % SAVED["linear"]["r2"],
                "%.4f" % lin_seen["r2"], "%.4f" % lin_new["r2"]],
               ["Gradient boosting", "%d%%" % REPORT["boosting"], "%.5f" % SAVED["boosting"]["train_r2"],
                "%.4f" % SAVED["boosting"]["r2"], "%.4f" % boo_seen["r2"], "%.4f" % boo_new["r2"]],
               ["XGBoost", "%d%%" % REPORT["xgboost"], "%.5f" % SAVED["xgboost"]["train_r2"],
                "%.4f" % SAVED["xgboost"]["r2"], "not re-run", "not re-run"]])
    score_rows = [["As written in 2022", "Guess the median price every time", "", "%.4f" % base["r2"],
                   "%.1f" % base["typical_miss"], "%.1f" % base["within_10"]],
                  ["As written in 2022", "Linear regression", len(keep), "%.4f" % lin_new["r2"],
                   "%.1f" % lin_new["typical_miss"], "%.1f" % lin_new["within_10"]],
                  ["As written in 2022", "Gradient boosting", len(keep), "%.4f" % boo_new["r2"],
                   "%.1f" % boo_new["typical_miss"], "%.1f" % boo_new["within_10"]]]
    for label, n_kept, lin_s, boo_s in rerun:
        score_rows.append([label, "Linear regression", n_kept, "%.4f" % lin_s["r2"],
                           "%.1f" % lin_s["typical_miss"], "%.1f" % lin_s["within_10"]])
        score_rows.append([label, "Gradient boosting", n_kept, "%.4f" % boo_s["r2"],
                           "%.1f" % boo_s["typical_miss"], "%.1f" % boo_s["within_10"]])
    score_rows.append([rerun[0][0], "Gradient boosting, all columns", len(names), "%.4f" % all_columns["r2"],
                       "%.1f" % all_columns["typical_miss"], "%.1f" % all_columns["within_10"]])
    write_csv("held-back-scores.csv",
              ["steps", "model", "columns", "r2_on_438_held_back", "typical_miss_pct", "pct_within_10pct_of_price"],
              score_rows)
    write_csv("new-file-check.csv", ["prices", "houses", "median", "under_100000"],
              [[label, s["n"], "%.0f" % s["median"], s["under"]] for label, s in files])
    write_csv("held-back-as-a-new-file.csv",
              ["model", "r2_prepared_with_training_steps", "r2_prepared_the_2022_test_file_way",
               "typical_miss_pct_training_steps", "typical_miss_pct_2022_way"],
              [["Linear regression", "%.4f" % lin_new["r2"], "%.4f" % broken_lin["r2"],
                "%.1f" % lin_new["typical_miss"], "%.1f" % broken_lin["typical_miss"]],
               ["Gradient boosting", "%.4f" % boo_new["r2"], "%.4f" % broken_boo["r2"],
                "%.1f" % boo_new["typical_miss"], "%.1f" % broken_boo["typical_miss"]]])
    write_csv("fold-check.csv", ["fold", "r2"],
              [[k + 1, "%.4f" % v] for k, v in enumerate(folds)] + [["mean", "%.4f" % (sum(folds) / len(folds))]])
    write_csv("what-goes-with-price.csv", ["column", "correlation_with_sale_price", "share_of_boosting_gain"],
              [[c, "%.2f" % v, ("%.3f" % dict((n, w) for w, n in weight)[c]) if c in chosen else ""]
               for v, c in link[:10]])
    write_csv("price-by-quality.csv", ["overall_quality", "houses", "median_sale_price"],
              [[g, k, "%.0f" % m] for g, k, m in by_quality])

    chart([("Linear, seen", lin_seen["r2"], "%.3f" % lin_seen["r2"], "", False),
           ("Linear, held back", lin_new["r2"], "%.3f" % lin_new["r2"], "report: 85%", True),
           ("Boosting, seen", boo_seen["r2"], "%.3f" % boo_seen["r2"], "", False),
           ("Boosting, held back", boo_new["r2"], "%.3f" % boo_new["r2"], "report: 95%", True),
           ("XGBoost, seen", SAVED["xgboost"]["train_r2"], "%.5f" % SAVED["xgboost"]["train_r2"], "", False),
           ("XGBoost, held back", SAVED["xgboost"]["r2"], "%.3f" % SAVED["xgboost"]["r2"], "report: 99%", True)],
          [("Rating %d" % g, m, money(m), "%d houses" % k, g in (5, 6, 7)) for g, k, m in by_quality])

    fold_mean = sum(folds) / len(folds)
    summary = """# Summary

- Data: {n:,} house sales in Ames, Iowa, with {cols} columns used. {fit:,} rows to learn from, {held} held back.
- The 2022 report gave accuracy as 85% (linear regression), 95% (gradient boosting) and 99% (XGBoost).
- On the {held} held-back houses the saved 2022 output shows R squared of {s_lin:.3f}, {s_boo:.3f} and {s_xgb:.3f}.
  The 99% is XGBoost's score on the rows it learned from ({s_xgb_seen:.5f}).
- Re-run here without scikit-learn: linear regression {lin:.4f} held back, gradient boosting {boo_seen:.4f} on
  training rows and {boo:.4f} held back. Five folds on the training rows: {fmin:.3f} to {fmax:.3f}, mean {fmean:.3f}.
- In money terms on the held-back houses: guessing the median price misses by {b_miss:.1f}% for the typical house,
  linear regression by {l_miss:.1f}%, gradient boosting by {g_miss:.1f}%.
- With every step learned from the training rows only: linear {c_lin:.3f}, gradient boosting {c_boo:.3f}.
  With graded columns in their real order as well: linear {o_lin:.3f}, gradient boosting {o_boo:.3f}.
  Gradient boosting on all {cols} columns: {all_r2:.3f}.
- Test file: the 2022 predictions have a median of {old_med}, with {old_under} of {old_n:,} under $100,000.
  In the training file the median sale is {sold_med} and {sold_under} of {sold_n:,} sold under $100,000.
  Prepared the 2022 way the re-run gives a median of {remade_med}. Prepared like the training rows: {mended_med}.
- The {held} held-back houses, prepared the 2022 test-file way: gradient boosting R squared {broken:.2f},
  typical miss {broken_miss:.0f}%.
- Sale price goes most closely with the overall quality rating (correlation {q:.2f}) and living area ({a:.2f}).
""".format(n=len(train), cols=len(names), fit=len(fit), held=len(held),
           s_lin=SAVED["linear"]["r2"], s_boo=SAVED["boosting"]["r2"], s_xgb=SAVED["xgboost"]["r2"],
           s_xgb_seen=SAVED["xgboost"]["train_r2"], lin=lin_new["r2"], boo_seen=boo_seen["r2"], boo=boo_new["r2"],
           fmin=min(folds), fmax=max(folds), fmean=fold_mean, b_miss=base["typical_miss"],
           l_miss=lin_new["typical_miss"], g_miss=boo_new["typical_miss"],
           c_lin=rerun[0][2]["r2"], c_boo=rerun[0][3]["r2"], o_lin=rerun[1][2]["r2"], o_boo=rerun[1][3]["r2"],
           all_r2=all_columns["r2"], old_med=money(files[1][1]["median"]), old_under=files[1][1]["under"],
           old_n=files[1][1]["n"], sold_med=money(sold["median"]), sold_under=sold["under"], sold_n=sold["n"],
           remade_med=money(files[2][1]["median"]), mended_med=money(files[3][1]["median"]),
           broken=broken_boo["r2"], broken_miss=broken_boo["typical_miss"],
           q=dict((c, v) for v, c in link)["OverallQual"], a=dict((c, v) for v, c in link)["GrLivArea"])
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)

    # ---- tests ----
    row_1 = dict(zip(chosen, test_2022_way[0]))
    checks = [
        ("T1  training file has 1,460 rows and 81 columns, test file 1,459 rows",
         len(train) == 1460 and len(train[0]) == 81 and len(test) == 1459),
        ("T2  the split is the 2022 one: 1,022 and 438 rows, same first five held-back rows",
         len(fit) == 1022 and len(held) == 438 and held[:5] == SAVED["first_held_back"]),
        ("T3  the lasso keeps the same 21 columns as in 2022", chosen == SAVED["selected"]),
        ("T4  linear regression matches the saved 2022 output to 9 decimals",
         all(abs(lin_new[k] - SAVED["linear"][k]) < 1e-9 for k in ("r2", "mae", "rmse"))),
        ("T5  gradient boosting matches the saved training score to 9 decimals",
         abs(boo_seen["r2"] - SAVED["boosting"]["train_r2"]) < 1e-9),
        ("T6  gradient boosting is within 0.001 of the saved held-back score",
         abs(boo_new["r2"] - SAVED["boosting"]["r2"]) < 0.001),
        ("T7  five-fold mean is within 0.005 of the saved 0.8504",
         abs(fold_mean - SAVED["boosting"]["fold_mean"]) < 0.005),
        ("T8  the boosting model leans most on overall quality, then living area",
         [n for _, n in weight[:2]] == ["OverallQual", "GrLivArea"] and abs(weight[0][0] - 0.48) < 0.01),
        ("T9  the test file prepared the 2022 way gives the first row the notebook printed",
         all(abs(row_1[c] - v) < 1e-6 for c, v in SAVED["test_row_1"].items())),
        ("T10 the 2022 predictions file: median $106,827 and 599 of 1,459 under $100,000",
         round(files[1][1]["median"]) == 106827 and files[1][1]["under"] == 599 and files[1][1]["n"] == 1459),
        ("T11 prepared the 2022 way, the re-run is also far below the training median",
         files[2][1]["median"] < 0.8 * sold["median"]),
        ("T12 prepared like the training rows, the median prediction is within 5% of it",
         abs(files[3][1]["median"] / sold["median"] - 1) < 0.05
         and abs(median(mended_linear) / sold["median"] - 1) < 0.05),
        ("T13 held-back houses prepared the 2022 way score below zero", broken_boo["r2"] < 0 and broken_lin["r2"] < 0),
        ("T14 no model beats 0.90 on the held-back houses",
         max(lin_new["r2"], boo_new["r2"], all_columns["r2"], SAVED["xgboost"]["r2"],
             *[s["r2"] for _, _, a, b in rerun for s in (a, b)]) < 0.90),
    ]
    failed = 0
    for label, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + label)
        failed += not ok
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
