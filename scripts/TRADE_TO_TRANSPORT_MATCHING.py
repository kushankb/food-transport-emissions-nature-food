"""
TRADE ITEM TO TRANSPORT COMMODITY MATCHING KEY
================================================

This file maps trade item codes (from Kastner 2010-2024 dataset)
to transport commodity names (from Supply_allocated files).

Total Trade Items: 301
Total Transport Commodities: 83

Mapping Type: MANY-TO-ONE (multiple trade items can map to same transport commodity)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import config

import pandas as pd

# ============================================================================
# MATCHING DICTIONARY
# ============================================================================

TRADE_TO_TRANSPORT_MAPPING = {
    # ========== CEREALS ==========
    15: 'Wheat and products',       # Wheat
    16: 'Wheat and products',       # Flour of wheat
    17: 'Wheat and products',       # Wheat and meslin
    18: 'Wheat and products',       # Bran of wheat
    19: 'Wheat and products',       # Germ of wheat
    20: 'Wheat and products',       # Starch of wheat

    27: 'Rice and products',        # Rice
    28: 'Rice and products',        # Rice, husked
    29: 'Rice and products',        # Rice, semi-milled or wholly milled
    31: 'Rice and products',        # Rice, broken
    33: 'Rice and products',        # Bran of rice

    44: 'Barley and products',      # Barley
    45: 'Barley and products',      # Barley, pot
    46: 'Barley and products',      # Barley, pearled
    48: 'Barley and products',      # Flour and grits of barley
    49: 'Barley and products',      # Malt
    51: 'Barley and products',      # Beer of barley, malted

    56: 'Maize and products',       # Maize (corn)
    57: 'Maize and products',       # Flour of maize
    58: 'Maize and products',       # Bran of maize
    59: 'Maize and products',       # Germ of maize
    60: 'Maize Germ Oil',           # Oil of maize
    61: 'Maize and products',       # Starch of maize

    71: 'Rye and products',         # Rye
    72: 'Rye and products',         # Flour of rye
    73: 'Rye and products',         # Bran of rye

    75: 'Oats',                     # Oats
    76: 'Oats',                     # Oats rolled

    79: 'Millet and products',      # Millet
    80: 'Millet and products',      # Flour of millet
    81: 'Millet and products',      # Bran of millet

    83: 'Sorghum and products',     # Sorghum
    84: 'Sorghum and products',     # Flour of sorghum
    85: 'Sorghum and products',     # Bran of sorghum

    89: 'Cereals, Other',           # Buckwheat
    92: 'Cereals, Other',           # Quinoa
    94: 'Cereals, Other',           # Fonio
    97: 'Cereals, Other',           # Triticale
    101: 'Cereals, Other',          # Canary seed
    103: 'Cereals, Other',          # Grain, mixed
    108: 'Cereals, Other',          # Cereals, nes

    # ========== ROOTS AND TUBERS ==========
    116: 'Potatoes and products',   # Potatoes
    117: 'Potatoes and products',   # Potatoes, frozen
    118: 'Potatoes and products',   # Potatoes, dried
    119: 'Potatoes and products',   # Tapioca of potatoes
    120: 'Potatoes and products',   # Flour of potatoes
    121: 'Potatoes and products',   # Starch of potatoes

    122: 'Sweet potatoes',          # Sweet potatoes
    123: 'Sweet potatoes',          # Flour of sweet potatoes

    125: 'Cassava and products',    # Cassava
    126: 'Cassava and products',    # Cassava dried
    127: 'Cassava and products',    # Tapioca of cassava
    128: 'Cassava and products',    # Flour of cassava
    129: 'Cassava and products',    # Starch of cassava

    135: 'Roots, Other',            # Yautia (cocoyam)
    136: 'Roots, Other',            # Taro (cocoyam)
    137: 'Yams',                    # Yams
    149: 'Roots, Other',            # Roots and tubers, nes

    # ========== SUGAR CROPS ==========
    156: 'Sugar cane',              # Sugar cane
    157: 'Sugar (Raw Equivalent)',  # Sugar cane, raw

    162: 'Sugar beet',              # Sugar beet
    163: 'Sugar (Raw Equivalent)',  # Sugar beet, raw

    164: 'Sugar (Raw Equivalent)',  # Sugar, raw centrifugal
    165: 'Sugar (Raw Equivalent)',  # Sugar, refined
    166: 'Sugar (Raw Equivalent)',  # Molasses
    167: 'Sugar (Raw Equivalent)',  # Sugar, nes
    168: 'Sugar (Raw Equivalent)',  # Fructose and syrup
    169: 'Sugar (Raw Equivalent)',  # Sugar crops, nes

    # ========== PULSES ==========
    176: 'Beans',                   # Beans, dry
    177: 'Beans',                   # Beans, dry, salted

    181: 'Pulses, Other and products',  # Broad beans, dry
    187: 'Peas',                        # Peas, dry
    191: 'Pulses, Other and products',  # Chickpeas
    195: 'Pulses, Other and products',  # Cowpeas, dry
    197: 'Pulses, Other and products',  # Pigeon peas
    201: 'Pulses, Other and products',  # Lentils
    203: 'Pulses, Other and products',  # Bambara beans
    205: 'Pulses, Other and products',  # Vetches
    210: 'Pulses, Other and products',  # Lupins
    211: 'Pulses, Other and products',  # Pulses, nes

    # ========== TREE NUTS ==========
    216: 'Nuts and products',       # Brazil nuts
    217: 'Nuts and products',       # Cashew nuts
    220: 'Nuts and products',       # Chestnut
    221: 'Nuts and products',       # Almonds
    222: 'Nuts and products',       # Walnuts
    223: 'Nuts and products',       # Pistachios
    224: 'Nuts and products',       # Kola nuts
    225: 'Nuts and products',       # Hazelnuts
    226: 'Nuts and products',       # Areca nuts
    234: 'Nuts and products',       # Nuts, nes

    # ========== OILCROPS ==========
    236: 'Soyabeans',               # Soyabeans
    237: 'Soyabean Oil',            # Oil of soybeans

    242: 'Groundnuts',              # Groundnuts (in shell)
    243: 'Groundnuts',              # Groundnuts, shelled
    244: 'Groundnut Oil',           # Oil of groundnuts

    249: 'Coconuts - Incl Copra',   # Coconuts
    251: 'Coconuts - Incl Copra',   # Copra
    252: 'Coconut Oil',             # Oil of coconut

    254: 'Palm Oil',                # Oil palm fruit
    257: 'Palm Oil',                # Oil, palm
    258: 'Palmkernel Oil',          # Oil, palm kernel

    260: 'Olives (including preserved)',  # Olives
    261: 'Olive Oil',                     # Oil of olives, virgin
    262: 'Olive Oil',                     # Oil of olives, residues

    263: 'Oilcrops, Other',         # Karite nuts (sheanuts)
    264: 'Oilcrops Oil, Other',     # Oil of karite nuts
    265: 'Oilcrops, Other',         # Castor oil seed
    266: 'Oilcrops Oil, Other',     # Oil of castor beans

    267: 'Sunflower seed',          # Sunflower seed
    268: 'Sunflowerseed Oil',       # Oil of sunflower seed

    270: 'Rape and Mustardseed',    # Rapeseed
    271: 'Rape and Mustard Oil',    # Oil of rapeseed

    275: 'Oilcrops, Other',         # Tung nuts
    276: 'Oilcrops Oil, Other',     # Oil of tung nuts
    277: 'Oilcrops, Other',         # Jojoba seed
    278: 'Oilcrops Oil, Other',     # Oil of jojoba

    280: 'Oilcrops, Other',         # Safflower seed
    281: 'Oilcrops Oil, Other',     # Oil of safflower

    289: 'Sesame seed',             # Sesame seed
    290: 'Sesameseed Oil',          # Oil of sesame seed

    292: 'Rape and Mustardseed',    # Mustard seed
    293: 'Rape and Mustard Oil',    # Oil of mustard seed

    296: 'Oilcrops, Other',         # Poppy seed
    297: 'Oilcrops Oil, Other',     # Oil of poppy seed

    299: 'Oilcrops, Other',         # Melonseed

    305: 'Oilcrops, Other',         # Tallowtree seed

    310: 'Oilcrops, Other',         # Kapokfruit
    311: 'Oilcrops, Other',         # Kapokseed
    312: 'Oilcrops Oil, Other',     # Oil of kapok

    333: 'Oilcrops, Other',         # Linseed
    334: 'Oilcrops Oil, Other',     # Oil of linseed

    336: 'Oilcrops, Other',         # Hempseed
    337: 'Oilcrops Oil, Other',     # Oil of hempseed

    339: 'Oilcrops, Other',         # Oilseeds, nes
    340: 'Oilcrops Oil, Other',     # Oil of oilseeds, nes

    # ========== VEGETABLES ==========
    358: 'Vegetables, other',       # Cabbages and other brassicas

    366: 'Vegetables, other',       # Artichokes
    367: 'Vegetables, other',       # Asparagus
    372: 'Vegetables, other',       # Lettuce and chicory
    373: 'Vegetables, other',       # Spinach
    378: 'Vegetables, other',       # Cassava leaves

    388: 'Tomatoes and products',   # Tomatoes
    389: 'Tomatoes and products',   # Tomatoes, paste
    390: 'Tomatoes and products',   # Tomatoes, peeled

    393: 'Vegetables, other',       # Cauliflowers and broccoli
    394: 'Vegetables, other',       # Pumpkins, squash and gourds
    397: 'Vegetables, other',       # Cucumbers and gherkins
    399: 'Vegetables, other',       # Eggplants (aubergines)
    401: 'Vegetables, other',       # Chillies and peppers, green
    402: 'Onions',                  # Onions, shallots, green
    403: 'Onions',                  # Onions, dry
    406: 'Onions',                  # Garlic
    407: 'Onions',                  # Leeks and other alliaceous vegetables

    414: 'Vegetables, other',       # Beans, green
    417: 'Vegetables, other',       # Peas, green
    420: 'Vegetables, other',       # Vegetables, leguminous nes
    423: 'Vegetables, other',       # String beans
    426: 'Vegetables, other',       # Carrots and turnips
    430: 'Vegetables, other',       # Okra
    446: 'Vegetables, other',       # Maize, green
    449: 'Vegetables, other',       # Mushrooms and truffles
    459: 'Vegetables, other',       # Chicory roots
    461: 'Vegetables, other',       # Carobs
    463: 'Vegetables, other',       # Vegetables, fresh nes

    # ========== FRUITS ==========
    486: 'Bananas',                 # Bananas
    489: 'Plantains',               # Plantains

    490: 'Oranges, Mandarines',     # Oranges
    491: 'Oranges, Mandarines',     # Oranges, juice, single-strength
    492: 'Oranges, Mandarines',     # Oranges, juice, concentrated

    495: 'Oranges, Mandarines',     # Tangerines, mandarins, clementines, satsumas
    496: 'Oranges, Mandarines',     # Tangerines, mandarins, juice, single-strength

    497: 'Lemons, Limes and products',  # Lemons and limes
    498: 'Lemons, Limes and products',  # Lemons and limes, juice, single-strength

    507: 'Grapefruit and products',     # Grapefruit (inc. pomelos)
    509: 'Grapefruit and products',     # Grapefruit, juice, single-strength
    510: 'Grapefruit and products',     # Grapefruit, juice, concentrated

    512: 'Citrus, Other',           # Citrus fruit, nes
    513: 'Citrus, Other',           # Citrus fruit, nes, juice, single-strength

    515: 'Apples and products',     # Apples
    516: 'Apples and products',     # Apples, juice, single-strength
    517: 'Apples and products',     # Apples, juice, concentrated

    521: 'Fruits, other',           # Pears
    522: 'Fruits, other',           # Pears, juice, single-strength

    523: 'Fruits, other',           # Quinces
    526: 'Fruits, other',           # Apricots
    527: 'Fruits, other',           # Apricots, dry
    528: 'Fruits, other',           # Apricots, juice, single-strength

    530: 'Fruits, other',           # Cherries, sour
    531: 'Fruits, other',           # Cherries
    532: 'Fruits, other',           # Cherries, juice, single-strength

    534: 'Fruits, other',           # Peaches and nectarines
    535: 'Fruits, other',           # Peaches and nectarines, juice, single-strength

    536: 'Fruits, other',           # Plums and sloes
    537: 'Fruits, other',           # Plums, dry (prunes)
    538: 'Fruits, other',           # Plums, juice, single-strength

    541: 'Fruits, other',           # Stone fruit, nes
    542: 'Fruits, other',           # Pome fruit, nes

    544: 'Fruits, other',           # Strawberries
    547: 'Fruits, other',           # Raspberries
    549: 'Fruits, other',           # Gooseberries
    550: 'Fruits, other',           # Currants
    552: 'Fruits, other',           # Blueberries
    554: 'Fruits, other',           # Cranberries
    558: 'Fruits, other',           # Berries nes

    560: 'Grapes and products (excl wine)',  # Grapes
    561: 'Grapes and products (excl wine)',  # Grapes, dry
    562: 'Grapes and products (excl wine)',  # Grapes, juice, single-strength
    564: 'Wine',                              # Wine

    567: 'Fruits, other',           # Watermelons
    568: 'Fruits, other',           # Melons, other (inc. cantaloupes)

    569: 'Fruits, other',           # Figs
    570: 'Fruits, other',           # Figs dried

    571: 'Fruits, other',           # Mangoes, mangosteens, guavas
    572: 'Fruits, other',           # Avocados

    574: 'Pineapples and products', # Pineapples
    # Codes 575-576 and a former 577 'Pineapples, canned' entry were removed:
    # none exists in the source dataset, which carries pineapple only as 574.
    # The duplicate 577 key they created was silently resolved by Python in
    # favour of the correct 'Dates' mapping below, so no result was affected.
    577: 'Dates',                   # Dates

    587: 'Fruits, other',           # Persimmons
    592: 'Fruits, other',           # Kiwi fruit
    600: 'Fruits, other',           # Papayas
    603: 'Fruits, other',           # Fruit, tropical fresh nes
    619: 'Fruits, other',           # Fruit, fresh nes

    # ========== STIMULANTS ==========
    656: 'Coffee and products',     # Coffee, green
    657: 'Coffee and products',     # Coffee, roasted
    658: 'Coffee and products',     # Coffee, extracts

    661: 'Cocoa Beans and products',    # Cocoa, beans
    662: 'Cocoa Beans and products',    # Cocoa, paste
    663: 'Cocoa Beans and products',    # Cocoa, butter
    664: 'Cocoa Beans and products',    # Cocoa, powder and cake
    665: 'Cocoa Beans and products',    # Chocolate products nes

    667: 'Tea (including mate)',    # Tea
    671: 'Tea (including mate)',    # Mate

    # ========== SPICES ==========
    687: 'Pepper',                  # Pepper (piper spp.)
    689: 'Pimento',                 # Pimento
    693: 'Cloves',                  # Cloves

    677: 'Spices, Other',           # Hops
    692: 'Spices, Other',           # Vanilla
    698: 'Spices, Other',           # Cinnamon (canella)
    702: 'Spices, Other',           # Nutmeg, mace and cardamoms
    711: 'Spices, Other',           # Anise, badian, fennel, coriander
    720: 'Spices, Other',           # Ginger
    723: 'Spices, Other',           # Spices, nes
    748: 'Spices, Other',           # Peppermint
    754: 'Spices, Other',           # Pyrethrum, dried

    # ========== ANIMAL PRODUCTS - MEAT ==========
    867: 'Bovine Meat',             # Meat, cattle
    868: 'Bovine Meat',             # Meat, cattle, boneless (beef & veal)

    977: 'Mutton & Goat Meat',      # Meat, sheep

    1017: 'Mutton & Goat Meat',     # Meat, goat

    1035: 'Pigmeat',                # Meat, pig
    1036: 'Pigmeat',                # Meat, pork

    1058: 'Poultry Meat',           # Meat, chicken
    1059: 'Poultry Meat',           # Meat, chicken, canned

    1069: 'Poultry Meat',           # Meat, duck
    1073: 'Poultry Meat',           # Meat, goose and guinea fowl
    1080: 'Poultry Meat',           # Meat, turkey

    1097: 'Bovine Meat',            # Meat, horse
    1108: 'Bovine Meat',            # Meat, ass
    1111: 'Mutton & Goat Meat',     # Meat, mule

    1127: 'Poultry Meat',           # Meat, bird nes

    1141: 'Poultry Meat',           # Meat, rabbit
    1163: 'Poultry Meat',           # Meat, game
    1166: 'Poultry Meat',           # Meat, nes

    # ========== OFFALS ==========
    869: 'Offals, Edible',          # Offals, cattle, edible
    947: 'Offals, Edible',          # Offals, buffaloes, edible
    978: 'Offals, Edible',          # Offals, sheep, edible
    1018: 'Offals, Edible',         # Offals, goats, edible
    1037: 'Offals, Edible',         # Offals, pigs, edible
    1060: 'Offals, Edible',         # Offals, chickens, edible
    1070: 'Offals, Edible',         # Offals, ducks, edible
    1074: 'Offals, Edible',         # Offals, geese and guinea fowls, edible
    1081: 'Offals, Edible',         # Offals, turkeys, edible
    1098: 'Offals, Edible',         # Offals, horses, edible
    1128: 'Offals, Edible',         # Offals, birds nes, edible
    1142: 'Offals, Edible',         # Offals, rabbits, edible
    1164: 'Offals, Edible',         # Offals, game, edible
    1167: 'Offals, Edible',         # Offals, nes, edible

    # ========== ANIMAL FATS ==========
    874: 'Fats, Animals, Raw',      # Fat, cattle
    876: 'Butter, Ghee',            # Butter of cow milk
    877: 'Butter, Ghee',            # Ghee, butteroil of cow milk

    894: 'Fats, Animals, Raw',      # Fat, buffaloes

    898: 'Butter, Ghee',            # Butter of buffalo milk
    899: 'Butter, Ghee',            # Ghee, butteroil of buffalo milk

    # (982 is 'Raw milk of sheep' in the source dataset, mapped below; a
    #  former 'Fat, sheep' entry under the same code was removed)

    1022: 'Fats, Animals, Raw',     # Fat, goats

    1038: 'Fats, Animals, Raw',     # Fat, pigs

    1064: 'Fats, Animals, Raw',     # Fat, poultry

    1099: 'Fats, Animals, Raw',     # Fat, horses

    # ========== DAIRY ==========
    882: 'Milk - Excluding Butter', # Milk, whole fresh cow
    883: 'Milk - Excluding Butter', # Milk, whole evaporated
    884: 'Milk - Excluding Butter', # Milk, whole condensed
    885: 'Milk - Excluding Butter', # Milk, whole dried
    886: 'Milk - Excluding Butter', # Milk, skim of cow
    887: 'Milk - Excluding Butter', # Milk, skimmed cow protein concentrate
    888: 'Milk - Excluding Butter', # Milk, skimmed dry
    889: 'Milk - Excluding Butter', # Milk, skimmed condensed
    890: 'Milk - Excluding Butter', # Milk, skimmed evaporated

    892: 'Milk - Excluding Butter', # Whey, dry
    893: 'Milk - Excluding Butter', # Whey, condensed

    896: 'Milk - Excluding Butter', # Milk, whole fresh buffalo
    897: 'Milk - Excluding Butter', # Milk, whole dried buffalo

    901: 'Milk - Excluding Butter', # Yoghurt
    902: 'Cream',                   # Cream, fresh

    907: 'Milk - Excluding Butter', # Cheese of cow milk, whole
    908: 'Milk - Excluding Butter', # Cheese of skimmed cow milk
    909: 'Milk - Excluding Butter', # Cheese of buffalo milk, whole
    910: 'Milk - Excluding Butter', # Cheese, processed

    982: 'Milk - Excluding Butter', # Milk, whole fresh sheep

    1020: 'Milk - Excluding Butter',    # Milk, whole fresh goat

    # ========== EGGS ==========
    1062: 'Eggs',                   # Eggs, hen, in shell
    1063: 'Eggs',                   # Eggs, hen, dried
    1071: 'Eggs',                   # Eggs, duck, in shell
    1075: 'Eggs',                   # Eggs, goose and guinea fowl, in shell
    1091: 'Eggs',                   # Eggs, other bird, in shell

    # ========== FISH & SEAFOOD ==========
    # NOTE: Keeping simple - all general fish mapped to Marine Fish, Other

    # General Fish (2761-2768) - All to Marine
    2761: 'Marine Fish, Other',    # Fish, fresh
    2762: 'Marine Fish, Other',    # Fish, frozen
    2763: 'Marine Fish, Other',    # Fish, dried, salted or smoked
    2764: 'Marine Fish, Other',    # Fish, canned
    2765: 'Marine Fish, Other',    # Fish, preparations, nes
    2768: 'Marine Fish, Other',    # Fish, meal

    # Fish Oils - Direct mapping
    2766: 'Fish, Liver Oil',       # Fish, liver oil
    2767: 'Fish, Body Oil',        # Fish, body oil

    # Crustaceans - All forms to same category
    2769: 'Crustaceans',           # Crustaceans, fresh
    2770: 'Crustaceans',           # Crustaceans, frozen
    2771: 'Crustaceans',           # Crustaceans, canned
    2772: 'Crustaceans',           # Crustaceans, preparations, nes

    # Molluscs - All forms to same category
    2775: 'Molluscs, Other',       # Molluscs, fresh
    2776: 'Molluscs, Other',       # Molluscs, frozen
    2777: 'Molluscs, Other',       # Molluscs, canned
    2778: 'Molluscs, Other',       # Molluscs, preparations, nes

    # Cephalopods - All forms to same category
    2781: 'Cephalopods',           # Cephalopods, fresh
    2782: 'Cephalopods',           # Cephalopods, frozen
    2783: 'Cephalopods',           # Cephalopods, canned
    2784: 'Cephalopods',           # Cephalopods, preparations, nes

    # Other Aquatic
    2785: 'Aquatic Plants',        # Aquatic plants
    2786: 'Aquatic Animals, Others',  # Aquatic animals, nes

    # Specific Fish Types (if in your data)
    # Demersal fish
    2911: 'Demersal Fish',         # Demersal fish (if exists)

    # Pelagic fish
    2921: 'Pelagic Fish',          # Pelagic fish (if exists)

}

# ============================================================================
# QUESTIONS FOR USER
# ============================================================================

UNCERTAIN_MAPPINGS = """
I need your help to map the following trade items to transport commodities.
The transport commodities available are:

FISH/SEAFOOD Transport Commodities:
  - Aquatic Animals, Others
  - Aquatic Plants
  - Cephalopods
  - Crustaceans
  - Demersal Fish
  - Fish, Body Oil
  - Fish, Liver Oil
  - Freshwater Fish
  - Marine Fish, Other
  - Molluscs, Other
  - Pelagic Fish

Trade Items Needing Mapping (Fish & Seafood - codes 2700s):
  - 2761: Fish, fresh
  - 2762: Fish, frozen
  - 2763: Fish, dried, salted or smoked
  - 2764: Fish, canned
  - 2765: Fish, preparations, nes
  - 2766: Fish, liver oil
  - 2767: Fish, body oil
  - 2768: Fish, meal
  - 2769: Crustaceans, fresh
  - 2770: Crustaceans, frozen
  - 2771: Crustaceans, canned
  - 2772: Crustaceans, preparations, nes
  - 2775: Molluscs, fresh
  - 2776: Molluscs, frozen
  - 2777: Molluscs, canned
  - 2778: Molluscs, preparations, nes
  - 2781: Cephalopods, fresh
  - 2782: Cephalopods, frozen
  - 2783: Cephalopods, canned
  - 2784: Cephalopods, preparations, nes
  - 2785: Aquatic plants
  - 2786: Aquatic animals, nes

QUESTIONS:
1. Should all "Fish, *" items (2761-2768) map to a general fish category?
   Or should we distinguish by type (fresh vs frozen vs dried)?

2. For Fish oils (2766, 2767) - do they map to "Fish, Liver Oil" and "Fish, Body Oil"?

3. Do the specific seafood types (Crustaceans, Molluscs, Cephalopods) map to their
   corresponding transport categories regardless of preparation (fresh/frozen/canned)?

4. Any other processed/manufactured items I should ask about?

Please let me know your preference for mapping these items!
"""

# ============================================================================
# CREATE LOOKUP DATAFRAME
# ============================================================================

def create_trade_transport_lookup():
    """
    Create a DataFrame with trade item to transport commodity mapping.

    Returns:
    --------
    pd.DataFrame with columns: ['Item_Code', 'Transport_Commodity']
    """
    df = pd.DataFrame([
        {'Item_Code': str(k), 'Transport_Commodity': v}
        for k, v in TRADE_TO_TRANSPORT_MAPPING.items()
    ])

    return df


# ============================================================================
# HELPER FUNCTION - Apply mapping to trade data
# ============================================================================

def apply_mapping_to_trade_data(df_trade, item_code_col='Item_Code'):
    """
    Apply the trade-to-transport mapping to a trade dataset.

    Parameters:
    -----------
    df_trade : pd.DataFrame
        Trade data with item codes
    item_code_col : str
        Name of the column containing item codes (default: 'Item_Code')

    Returns:
    --------
    pd.DataFrame
        Trade data with added 'Transport_Commodity' column
    """

    df_lookup = create_trade_transport_lookup()

    # Ensure item codes are strings
    df_trade = df_trade.copy()
    df_trade[item_code_col] = df_trade[item_code_col].astype(str)

    # Merge
    df_result = df_trade.merge(
        df_lookup,
        left_on=item_code_col,
        right_on='Item_Code',
        how='left'
    )

    # Check coverage
    total_rows = len(df_trade)
    mapped_rows = df_result['Transport_Commodity'].notna().sum()
    coverage = mapped_rows / total_rows * 100

    print(f"\n=== MAPPING COVERAGE ===")
    print(f"Total trade rows: {total_rows:,}")
    print(f"Mapped to transport: {mapped_rows:,} ({coverage:.1f}%)")

    if mapped_rows < total_rows:
        unmapped = df_result[df_result['Transport_Commodity'].isna()][item_code_col].unique()
        print(f"\n⚠️  {len(unmapped)} item codes without mapping:")
        print(f"   {sorted([int(x) for x in unmapped if x.isdigit()])[:20]}")

    return df_result


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":

    print("="*70)
    print("TRADE TO TRANSPORT COMMODITY MAPPING")
    print("="*70)

    # Create lookup dataframe
    df_lookup = create_trade_transport_lookup()

    print(f"\n✓ Created mapping for {len(df_lookup)} trade items")
    print(f"✓ Mapping to {df_lookup['Transport_Commodity'].nunique()} transport commodities")

    # Show summary by transport commodity
    print("\n=== MAPPING SUMMARY ===")
    commodity_counts = df_lookup.groupby('Transport_Commodity').size().sort_values(ascending=False)
    print(f"\nTop 10 transport commodities by number of trade items:")
    for commodity, count in commodity_counts.head(10).items():
        print(f"  {commodity:40s}: {count:3d} trade items")

    # Show sample mappings
    print(f"\n=== SAMPLE MAPPINGS ===")
    print(df_lookup.head(20).to_string(index=False))

    # Save to CSV
    output_file = str(config.TRADE_TRANSPORT_LOOKUP)
    df_lookup.to_csv(output_file, index=False)
    print(f"\n✓ Saved lookup table to: {output_file}")

    # Show fish items mapping
    print("\n=== FISH & SEAFOOD ITEMS ===")
    fish_codes = ['2761', '2762', '2763', '2764', '2765', '2766', '2767', '2768',
                  '2769', '2770', '2771', '2772', '2775', '2776', '2777', '2778',
                  '2781', '2782', '2783', '2784', '2785', '2786']
    df_fish = df_lookup[df_lookup['Item_Code'].isin(fish_codes)]
    print(df_fish.to_string(index=False))

    print("\n=== LIVESTOCK PRODUCT SUMMARY ===")
    livestock_commodities = ['Bovine Meat', 'Mutton & Goat Meat', 'Pigmeat', 'Poultry Meat',
                             'Offals, Edible', 'Fats, Animals, Raw', 'Butter, Ghee',
                             'Milk - Excluding Butter', 'Cream', 'Eggs']
    df_livestock = df_lookup[df_lookup['Transport_Commodity'].isin(livestock_commodities)]
    livestock_summary = df_livestock.groupby('Transport_Commodity').size().sort_values(ascending=False)
    print("\nLivestock products:")
    for commodity, count in livestock_summary.items():
        print(f"  {commodity:30s}: {count:3d} trade items")
