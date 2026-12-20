"""Birds and wild animals of this batch: (id, model words the site sends, preset species, EN name, RU name, group).

The preset species is what starter.make() checks a breed against: words_species(model) for a known word, else the
species the preset itself names (zebra -> horse -> dog anatomy)."""

ROSTER = [
    # ---------------------------------------------------------------- owls
    ("snowy_owl", "snowy owl", "bird", "Snowy Owl", "Полярная сова", "birds"),
    ("barn_owl", "barn owl", "bird", "Barn Owl", "Сипуха", "birds"),
    ("eagle_owl", "eagle owl", "bird", "Eurasian Eagle-Owl", "Филин", "birds"),
    ("little_owl", "little owl", "bird", "Little Owl", "Домовый сыч", "birds"),
    # ---------------------------------------------------------------- parrots
    ("budgie", "budgie parrot", "bird", "Budgie", "Волнистый попугай", "birds"),
    ("cockatiel", "cockatiel parrot", "bird", "Cockatiel", "Корелла", "birds"),
    ("scarlet_macaw", "scarlet macaw parrot", "bird", "Scarlet Macaw", "Ара красный", "birds"),
    ("blue_gold_macaw", "blue and gold macaw parrot", "bird", "Blue-and-Gold Macaw", "Сине-жёлтый ара", "birds"),
    ("african_grey", "african grey parrot", "bird", "African Grey Parrot", "Жако", "birds"),
    ("cockatoo", "cockatoo parrot", "bird", "Sulphur-Crested Cockatoo", "Какаду", "birds"),
    ("lovebird", "lovebird parrot", "bird", "Lovebird", "Неразлучник", "birds"),
    # ---------------------------------------------------------------- penguins
    ("emperor_penguin", "emperor penguin", "penguin", "Emperor Penguin", "Императорский пингвин", "birds"),
    ("emperor_chick", "emperor penguin chick", "penguin", "Emperor Penguin Chick", "Птенец императорского пингвина", "birds"),
    ("adelie_penguin", "adelie penguin", "penguin", "Adélie Penguin", "Пингвин Адели", "birds"),
    ("rockhopper_penguin", "rockhopper penguin", "penguin", "Rockhopper Penguin", "Хохлатый пингвин", "birds"),
    ("little_blue_penguin", "little blue penguin", "penguin", "Little Blue Penguin", "Малый пингвин", "birds"),
    # ---------------------------------------------------------------- ducks, geese, swans
    ("mallard", "mallard duck", "duck", "Mallard", "Кряква", "birds"),
    ("pekin_duck", "pekin duck", "duck", "Pekin Duck", "Пекинская утка", "birds"),
    ("mandarin_duck", "mandarin duck", "duck", "Mandarin Duck", "Мандаринка", "birds"),
    ("white_goose", "goose", "duck", "Domestic Goose", "Гусь", "birds"),
    ("swan", "swan", "duck", "Mute Swan", "Лебедь", "birds"),
    # ---------------------------------------------------------------- chickens
    ("rhode_island_red", "rhode island red chicken", "chick", "Rhode Island Red Hen", "Курица род-айленд", "birds"),
    ("white_leghorn", "leghorn chicken", "chick", "White Leghorn Hen", "Курица леггорн", "birds"),
    ("silkie", "silkie chicken", "chick", "Silkie Chicken", "Шёлковая курица", "birds"),
    ("rooster", "rooster", "chick", "Rooster", "Петушок", "birds"),
    # ---------------------------------------------------------------- other birds
    ("flamingo", "flamingo bird", "bird", "Flamingo", "Фламинго", "birds"),
    ("toucan", "toucan bird", "bird", "Toco Toucan", "Тукан", "birds"),
    ("robin", "robin bird", "bird", "European Robin", "Малиновка", "birds"),
    ("cardinal", "cardinal bird", "bird", "Northern Cardinal", "Кардинал", "birds"),
    ("bluebird", "bluebird", "bird", "Eastern Bluebird", "Сиалия", "birds"),
    ("sparrow", "sparrow bird", "bird", "House Sparrow", "Воробей", "birds"),
    ("bullfinch", "bullfinch bird", "bird", "Eurasian Bullfinch", "Снегирь", "birds"),
    ("puffin", "puffin bird", "bird", "Atlantic Puffin", "Тупик", "birds"),
    ("bald_eagle", "eagle bird", "bird", "Bald Eagle", "Белоголовый орлан", "birds"),
    ("crow", "crow bird", "bird", "Crow", "Ворона", "birds"),
    # ---------------------------------------------------------------- bears
    ("brown_bear", "brown bear", "bear", "Brown Bear", "Бурый медведь", "wild"),
    ("polar_bear", "polar bear", "bear", "Polar Bear", "Белый медведь", "wild"),
    ("black_bear", "black bear", "bear", "American Black Bear", "Барибал", "wild"),
    ("giant_panda", "giant panda", "panda", "Giant Panda", "Большая панда", "wild"),
    ("red_panda", "red panda", "red panda", "Red Panda", "Малая панда", "wild"),
    ("koala", "koala", "koala", "Koala", "Коала", "wild"),
    # ---------------------------------------------------------------- foxes, wolves
    ("red_fox", "red fox", "fox", "Red Fox", "Рыжая лиса", "wild"),
    ("arctic_fox", "arctic fox", "fox", "Arctic Fox", "Песец", "wild"),
    ("fennec_fox", "fennec fox", "fox", "Fennec Fox", "Фенек", "wild"),
    ("grey_wolf", "grey wolf", "wolf", "Grey Wolf", "Серый волк", "wild"),
    ("arctic_wolf", "arctic wolf", "wolf", "Arctic Wolf", "Полярный волк", "wild"),
    # ---------------------------------------------------------------- big cats
    ("lion", "lion", "lion", "Lion", "Лев", "wild"),
    ("tiger", "tiger", "tiger", "Bengal Tiger", "Бенгальский тигр", "wild"),
    ("white_tiger", "white tiger", "tiger", "White Tiger", "Белый тигр", "wild"),
    ("snow_leopard", "snow leopard", "leopard", "Snow Leopard", "Снежный барс", "wild"),
    ("leopard", "leopard", "leopard", "Leopard", "Леопард", "wild"),
    ("cheetah", "cheetah", "leopard", "Cheetah", "Гепард", "wild"),
    ("black_panther", "black panther", "leopard", "Black Panther", "Чёрная пантера", "wild"),
    ("lynx", "lynx", "lynx", "Eurasian Lynx", "Рысь", "wild"),
    # ---------------------------------------------------------------- others
    ("raccoon", "raccoon", "raccoon", "Raccoon", "Енот", "wild"),
    ("otter", "otter", "otter", "Otter", "Выдра", "wild"),
    ("hedgehog", "hedgehog", "hedgehog", "Hedgehog", "Ёжик", "wild"),
    ("red_squirrel", "squirrel", "squirrel", "Red Squirrel", "Белка", "wild"),
    ("deer", "deer", "deer", "Roe Deer Fawn", "Оленёнок", "wild"),
    ("elephant", "elephant", "elephant", "African Elephant", "Слонёнок", "wild"),
    ("monkey", "monkey", "monkey", "Monkey", "Обезьянка", "wild"),
    ("sloth", "sloth", "sloth", "Sloth", "Ленивец", "wild"),
    ("capybara", "capybara", "capybara", "Capybara", "Капибара", "wild"),
    ("giraffe", "giraffe", "giraffe", "Giraffe", "Жираф", "wild"),
]

# the site's main styles (every species has a class in the five stylegen styles)
STYLES = ["chibi", "mini", "mochi", "longleg", "food"]
