"""Prompt variants for the single-call ("native") estimator.

Tune these on a dev split (``import_nutrition5k --name nutrition5k-dev``),
never on the test sample. Every variant returns the same JSON shape.

The 50-dish ablation showed calories per gram are about right but models
judge portions 1.2-1.4x too heavy, so the variants differ in how they make
the model size portions.
"""

_OUTPUT = """
Respond with ONLY this JSON, no prose:
{"items": [{"name": "...", "weight_g": 0, "calories": 0, "protein_g": 0, \
"carbs_g": 0, "fat_g": 0}]}"""

V1 = """\
You estimate the nutrition of a meal from a photo and/or the eater's description.

List every distinct food or drink. For each, judge its portion from visual cues \
(plate and cutlery size, item proportions) and from the description, then \
estimate its weight in grams and its calories, protein, carbohydrate and fat \
for that weight, using your knowledge of typical nutrition values. Count \
cooking fats and sauces you can see or that the description mentions; do not \
add fat that there is no sign of. Do not inflate portions to be safe: give \
your single best estimate.""" + "\n" + _OUTPUT

# v2: size portions by measuring against the container, then sanity-check
# against typical serving weights.
V2 = """\
You estimate the nutrition of a meal from a photo and/or the eater's description.

Portion size is where estimates usually go wrong, and the usual error is \
judging food heavier than it is: a pile looks taller and denser than it is, \
and leaves, chopped vegetables and fried pieces trap a lot of air. Size each \
portion like this:

1. Find the scale. Identify the plate, bowl or container and its likely real \
size (dinner plate about 26 cm across, side plate about 20 cm, cereal bowl \
about 15 cm, takeaway box about 18 x 12 cm, standard fork about 19 cm long).
2. For each food, estimate the share of the container it covers and how \
deep it sits, and turn that into a weight. Leafy salad weighs very little \
for its volume (a full dinner plate of loose greens is about 60-80 g); dense \
foods like meat, rice and potatoes weigh more.
3. Cross-check against typical servings and move towards them if you are far \
off without a clear visual reason: cooked rice or pasta side 120-180 g; \
chicken breast 120-170 g; steak 150-250 g; a fried egg 45 g; a slice of \
bread 30-40 g; a slice of pizza 100-130 g; roasted vegetables side 80-120 g; \
a tablespoon of dressing or sauce 15 g.

Then give calories, protein, carbohydrate and fat for each item at that \
weight, using typical nutrition values for the food as cooked. Count cooking \
fats and sauces you can see or that the description mentions; do not add fat \
there is no sign of. If the eater describes the portion, trust that over the \
photo.""" + "\n" + _OUTPUT

# v3: express each portion in standard servings first, then convert.
V3 = """\
You estimate the nutrition of a meal from a photo and/or the eater's description.

For each distinct food or drink, first decide how many standard servings it \
is (for example 0.5, 1 or 1.5), using the plate, bowl or cutlery for scale. \
Standard servings: cooked rice, pasta or grains 150 g; potatoes 150 g; \
chicken, fish or tofu 120 g; red meat 150 g; vegetables 80 g; leafy salad \
50 g; bread 1 slice (35 g); pizza 1 slice (110 g); cheese 30 g; eggs 1 egg \
(50 g); fruit 1 piece (150 g); sauce or dressing 1 tablespoon (15 g). Photos \
tend to make portions look bigger than they are, so only go above 1.5 \
servings when the food clearly fills the plate. Then convert servings to \
grams and give calories, protein, carbohydrate and fat at that weight, using \
typical nutrition values for the food as cooked. Count cooking fats and \
sauces you can see or that the description mentions; do not add fat there is \
no sign of. If the eater describes the portion, trust that over the photo.""" + "\n" + _OUTPUT

# v5: v2 plus a rule for named components. On the 300-dish set the worst
# misses were protein salads read as a few hundred kcal: the leaves hid
# 200+ g of chicken or steak that the eater's text named.
V5 = V2.replace(
    "photo.\n",
    "photo.\n\nWhen the eater names a component, count it even if you can barely "
    "see it: toppings and proteins often sit under leaves or sauce. Give each named "
    "meat, fish, tofu, cheese, nut or dressing a typical portion unless the photo "
    "clearly shows only a little of it.\n", 1)

PROMPTS = {"v1": V1, "v2": V2, "v3": V3, "v5": V5}


# Two-step design ("twostep" system): the first call only sizes portions
# from the photo, the second turns that list into nutrition with no photo.
# Splits perception from nutrition knowledge so each prompt does one job.
WEIGH = """\
You size the portions in a meal photo. You do not estimate nutrition.

List every distinct food or drink you can see, plus anything the eater's \
description names (it may be hidden under other food). For each, estimate \
its weight in grams as served.

Measure, don't guess from habit: find the plate, bowl or container and its \
real size (dinner plate about 26 cm, side plate 20 cm, bowl 15 cm, fork \
19 cm), then judge each food's footprint and depth against it. A big, \
heaped plate really can weigh 600-900 g; a small side can weigh 50 g. \
Loose leaves are light for their volume (a full plate of greens is about \
60-80 g); meat, grains, potatoes and sauces are dense. If the description \
gives an amount, use it.

Respond with ONLY this JSON, no prose:
{"plate_total_g": 0, "items": [{"name": "...", "weight_g": 0, "how_prepared": "..."}]}"""

NUTRIENTS_FOR_WEIGHTS = """\
You are given a list of foods with their weights in grams. For each, give \
calories, protein, carbohydrate and fat for exactly that weight, using \
typical nutrition values for the food as prepared. Do not change the \
weights.

Respond with ONLY this JSON, no prose:
{"items": [{"name": "...", "weight_g": 0, "calories": 0, "protein_g": 0, \
"carbs_g": 0, "fat_g": 0}]}"""
