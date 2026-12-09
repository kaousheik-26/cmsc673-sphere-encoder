"""Image-prompt x sound-prompt pairs for 'images that sound' on the 14 event classes.
Per class: 4 image prompts x 3 sound prompts. The LAST image prompt and LAST sound prompt are held out:
train pairs = first 3 images x first 2 sounds (6 per class); test pair = held-out image x held-out sound.
imagenet = ImageNet class ids used for the zero-shot SE2 image side (released SE2 is class-conditional).

PAIRS[cls] = (4 image prompts, 3 sound prompts, ImageNet ids (may be empty)). 14 classes -> 84 train pairs, 14 test pairs.
The pair index used everywhere (its_data/pairXXX) is the position in pair_list(): train pairs first, then test pairs.
Usage (library, no script): from its_pairs import PAIRS, pair_list; train, test = pair_list()"""
PAIRS = {
    "bird_chirp": (["a painting of birds on branches, grayscale", "a lithograph of a flock of birds in a tree, grayscale",
                    "a charcoal drawing of songbirds, grayscale", "an etching of sparrows on a fence, grayscale"],
                   ["birds chirping", "a bird singing", "small birds tweeting"], [11, 12, 13]),
    "dog_bark": (["a painting of dogs, grayscale", "a lithograph of a puppy, grayscale",
                  "a charcoal drawing of a corgi, grayscale", "an etching of hunting dogs, grayscale"],
                 ["a dog barking", "dogs barking", "a puppy yapping"], [263, 207, 235]),
    "cat_meow": (["a painting of kittens, grayscale", "a lithograph of a cat, grayscale",
                  "a charcoal drawing of a sleeping cat, grayscale", "an etching of a cat on a windowsill, grayscale"],
                 ["a cat meowing", "a kitten meowing", "a cat crying"], [281, 282, 285]),
    "rooster_crow": (["a painting of a rooster, grayscale", "a lithograph of a rooster on a fence, grayscale",
                      "a charcoal drawing of a cockerel, grayscale", "an etching of a farmyard rooster, grayscale"],
                     ["a rooster crowing", "a rooster crows loudly", "cock-a-doodle-doo"], [7]),
    "duck_quack": (["a painting of ducks on a pond, grayscale", "a lithograph of a duck, grayscale",
                    "a charcoal drawing of mallards, grayscale", "an etching of ducks swimming, grayscale"],
                   ["a duck quacking", "ducks quacking", "a duck quacks"], [97]),
    "sheep_bleat": (["a painting of sheep in a field, grayscale", "a lithograph of a goat, grayscale",
                     "a charcoal drawing of a lamb, grayscale", "an etching of a flock of sheep, grayscale"],
                    ["a sheep bleating", "a goat bleating", "lambs baaing"], [348, 349]),
    "pig_oink": (["a painting of pigs, grayscale", "a lithograph of a pig, grayscale",
                  "a charcoal drawing of piglets, grayscale", "an etching of a pig in a pen, grayscale"],
                 ["a pig oinking", "pigs grunting", "a pig squealing"], [341]),
    "horse_neigh": (["a painting of horses, grayscale", "a lithograph of a horse, grayscale",
                     "a charcoal drawing of a galloping horse, grayscale", "an etching of a horse in a stable, grayscale"],
                    ["a horse neighing", "a horse whinnies", "horses neighing"], [339]),
    "cow_moo": (["a painting of cows in a meadow, grayscale", "a lithograph of a cow, grayscale",
                 "a charcoal drawing of cattle, grayscale", "an etching of a cow in a barn, grayscale"],
                ["a cow mooing", "cows mooing", "a cow moos"], [345, 346]),
    "frog_croak": (["a painting of frogs on lily pads, grayscale", "a lithograph of a frog, grayscale",
                    "a charcoal drawing of a toad, grayscale", "an etching of a frog by a pond, grayscale"],
                   ["a frog croaking", "frogs croaking", "a frog ribbits"], [30, 31]),
    "pigeon_coo": (["a painting of pigeons, grayscale", "a lithograph of a dove, grayscale",
                    "a charcoal drawing of pigeons on a roof, grayscale", "an etching of doves, grayscale"],
                   ["a pigeon cooing", "doves cooing", "pigeons cooing"], []),
    "church_bell": (["a painting of castle towers, grayscale", "a lithograph of a church bell tower, grayscale",
                     "a charcoal drawing of a cathedral, grayscale", "an etching of a village church, grayscale"],
                    ["bell ringing", "church bells ringing", "a bell tolling"], [442, 497]),
    "gunshot": (["a painting of soldiers with rifles, grayscale", "a lithograph of a revolver, grayscale",
                 "a charcoal drawing of a battlefield, grayscale", "an etching of a cannon, grayscale"],
                ["gunshots", "a gun firing", "gunfire"], [764, 763, 471]),
    "cough": (["a painting of a sick man in bed, grayscale", "a lithograph of a person coughing, grayscale",
               "a charcoal drawing of a doctor and patient, grayscale", "an etching of an old man with a scarf, grayscale"],
              ["a person coughing", "someone coughs", "a man coughing"], []),
}


def pair_list():
    """Return (train, test) lists of dicts {cls, image_prompt, audio_prompt, split}.
    Order: classes in PAIRS order; within a class, image prompt major, sound prompt minor."""
    tr, te = [], []
    for c, (imgs, auds, _) in PAIRS.items():
        for i in imgs[:3]:
            for a in auds[:2]:
                tr.append(dict(cls=c, image_prompt=i, audio_prompt=a, split="train"))
        te.append(dict(cls=c, image_prompt=imgs[3], audio_prompt=auds[2], split="test"))
    return tr, te
