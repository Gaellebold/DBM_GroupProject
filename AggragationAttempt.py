import pandas as pd
import re
import ast
from rapidfuzz import process, fuzz


# =========================
# 1. Load data
# =========================

recipes_df = pd.read_csv("Data/recipes_data.csv")
nutrition_df = pd.read_csv("Data/nutrition.csv")

INGREDIENT_COL = "NER"
NUTRITION_NAME_COL = "name"


# =========================
# 2. Cleaning
# =========================

def singularize_word(word):
    if len(word) <= 3:
        return word

    if word.endswith("ies"):
        return word[:-3] + "y"

    if word.endswith("oes"):
        return word[:-2]

    if word.endswith("es") and not word.endswith(("ses", "xes")):
        return word[:-2]

    if word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]

    return word


def clean(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()

    # replace separators with spaces
    text = re.sub(r"[/_,;:()\[\]{}\-]", " ", text)

    # remove numbers
    text = re.sub(r"\b\d+(\.\d+)?\b", " ", text)

    # remove units
    units = [
        "cup", "cups", "tbsp", "tsp", "tablespoon", "tablespoons",
        "teaspoon", "teaspoons", "oz", "ounce", "ounces",
        "gram", "grams", "g", "kg", "ml", "liter", "liters",
        "lb", "lbs", "pound", "pounds"
    ]

    for unit in units:
        text = re.sub(rf"\b{unit}\b", " ", text)

    # remove preparation / weak descriptive words
    stop_words = [
        "chopped", "diced", "sliced", "minced", "crushed",
        "shredded", "grated", "peeled", "seeded", "drained",
        "rinsed", "prepared", "optional", "fresh", "frozen",
        "large", "small", "medium", "extra", "whole",
        "to", "taste", "for", "garnish"
    ]

    for word in stop_words:
        text = re.sub(rf"\b{word}\b", " ", text)

    # remove non-letters
    text = re.sub(r"[^a-z\s]", " ", text)

    # normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # singularize each token
    words = [singularize_word(w) for w in text.split()]
    text = " ".join(words)

    return text.strip()


# =========================
# 3. Parse NER list
# =========================

def parse_ner(value):
    if pd.isna(value):
        return []

    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    return [value]


# =========================
# 4. Extract ingredients from NER
# =========================

all_ingredients = []

for value in recipes_df[INGREDIENT_COL]:
    all_ingredients.extend(parse_ner(value))

ingredients = pd.Series(all_ingredients)
ingredients = ingredients.apply(clean)

# remove empty / garbage values
ingredients = ingredients[ingredients != ""]
ingredients = ingredients[ingredients.str.len() >= 3]
ingredients = ingredients[~ingredients.str.fullmatch(r"[a-z]{1,2}")]
ingredients = ingredients[ingredients.str.contains(r"[aeiou]", regex=True)]

garbage_values = [
    "xxx", "xxxx", "unknown", "none", "ingredient",
    "ingredients", "food", "item"
]

ingredients = ingredients[~ingredients.isin(garbage_values)]
ingredients = ingredients.drop_duplicates().reset_index(drop=True)

print("Unique cleaned ingredients:", len(ingredients))


# =========================
# 5. Prepare nutrition names
# =========================

nutrition_df["clean_nutrition_name"] = nutrition_df[NUTRITION_NAME_COL].apply(clean)

nutrition_names = (
    nutrition_df["clean_nutrition_name"]
    .dropna()
    .astype(str)
)

nutrition_names = nutrition_names[nutrition_names != ""]
nutrition_names = nutrition_names[nutrition_names.str.len() >= 3]
nutrition_names = nutrition_names.drop_duplicates().tolist()

print("Unique nutrition names:", len(nutrition_names))


# =========================
# 6. Exact match lookup
# =========================

nutrition_set = set(nutrition_names)


# =========================
# 7. Matching
# =========================

matches = []

for ingredient in ingredients:

    # 1. Exact match
    if ingredient in nutrition_set:
        matches.append({
            "ingredient": ingredient,
            "matched_nutrition": ingredient,
            "score": 100,
            "method": "exact"
        })
        continue

    # 2. Better fuzzy match for subset-token problems
    match = process.extractOne(
        ingredient,
        nutrition_names,
        scorer=fuzz.token_set_ratio,
        score_cutoff=60
    )

    if match:
        matched_name, score, _ = match
        matches.append({
            "ingredient": ingredient,
            "matched_nutrition": matched_name,
            "score": score,
            "method": "token_set"
        })
    else:
        matches.append({
            "ingredient": ingredient,
            "matched_nutrition": None,
            "score": 0,
            "method": "no_match"
        })


matches_df = pd.DataFrame(matches)


# =========================
# 8. Add match quality labels
# =========================

def classify(score):
    if score >= 90:
        return "very_good"
    elif score >= 80:
        return "good"
    elif score >= 70:
        return "ok"
    else:
        return "bad"


matches_df["quality"] = matches_df["score"].apply(classify)


# =========================
# 9. Evaluation
# =========================

print("\n=== Matching Results ===")
print("Total tested:", len(matches_df))

print("\n>= 90 (sehr gut):", (matches_df["score"] >= 90).sum())
print(">= 80 (gut):     ", (matches_df["score"] >= 80).sum())
print(">= 70 (ok):      ", (matches_df["score"] >= 70).sum())
print("< 70 (schlecht): ", (matches_df["score"] < 70).sum())

print("\nAverage score:", round(matches_df["score"].mean(), 2))

print("\nMethods:")
print(matches_df["method"].value_counts())

print("\nQuality:")
print(matches_df["quality"].value_counts())

print("\nTop Matches:")
print(matches_df.sort_values("score", ascending=False).head(25))

print("\nWorst Matches:")
print(matches_df.sort_values("score", ascending=True).head(25))


# =========================
# 10. Save result
# =========================

matches_df.to_csv("Data/ingredient_matching_evaluation_optimized.csv", index=False)

accepted_df = matches_df[matches_df["score"] >= 90]
accepted_df.to_csv("Data/ingredient_matching_accepted_score90.csv", index=False)

print("\nSaved files:")
print("Data/ingredient_matching_evaluation_optimized.csv")
print("Data/ingredient_matching_accepted_score90.csv")


# =========================
# 11. Recipe-level coverage
# =========================

MATCH_THRESHOLD = 70

# Dictionary: ingredient -> score
score_lookup = dict(zip(matches_df["ingredient"], matches_df["score"]))

recipe_results = []

for _, row in recipes_df.iterrows():
    recipe_id = row.get("id")
    recipe_name = row.get("title") if "title" in recipes_df.columns else row.get("name")

    raw_ingredients = parse_ner(row[INGREDIENT_COL])
    cleaned_ingredients = [clean(x) for x in raw_ingredients]

    # gleiche Filter wie oben anwenden
    cleaned_ingredients = [
        x for x in cleaned_ingredients
        if x != ""
        and len(x) >= 3
        and re.fullmatch(r"[a-z]{1,2}", x) is None
        and re.search(r"[aeiou]", x)
        and x not in garbage_values
    ]

    total_ingredients = len(cleaned_ingredients)

    if total_ingredients == 0:
        recipe_results.append({
            "recipe_id": recipe_id,
            "recipe_name": recipe_name,
            "total_ingredients": 0,
            "matched_ingredients": 0,
            "coverage_percent": 0,
            "all_ingredients_matched": False
        })
        continue

    matched_count = sum(
        1 for ingredient in cleaned_ingredients
        if score_lookup.get(ingredient, 0) >= MATCH_THRESHOLD
    )

    coverage_percent = matched_count / total_ingredients * 100

    recipe_results.append({
        "recipe_id": recipe_id,
        "recipe_name": recipe_name,
        "total_ingredients": total_ingredients,
        "matched_ingredients": matched_count,
        "coverage_percent": round(coverage_percent, 2),
        "all_ingredients_matched": matched_count == total_ingredients
    })


recipe_coverage_df = pd.DataFrame(recipe_results)

print("\n=== Recipe-level Coverage ===")
print("Total recipes:", len(recipe_coverage_df))

print(
    "Recipes where ALL ingredients matched >= 70:",
    recipe_coverage_df["all_ingredients_matched"].sum()
)

print(
    "Share of recipes fully matched:",
    round(recipe_coverage_df["all_ingredients_matched"].mean() * 100, 2),
    "%"
)

print("\nCoverage distribution:")
print(recipe_coverage_df["coverage_percent"].describe())

print("\nTop fully matched recipes:")
print(
    recipe_coverage_df[recipe_coverage_df["all_ingredients_matched"]]
    .head(20)
)

recipe_coverage_df.to_csv(
    "Data/recipe_ingredient_coverage_score70.csv",
    index=False
)

print("\nSaved file:")
print("Data/recipe_ingredient_coverage_score70.csv")