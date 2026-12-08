"""Candidate classes of recurring, separated sound events (barks, meows, crows, bells...), not continuous sounds.
Shared by events_stats.py and prep_data15.py.
name: (AudioSet mids, caption regex for AudioCaps, 3 training captions, 1 unseen caption)

EVENTS     : all 21 candidate classes. The caption regexes of all of them are used as conflict checks in
             prep_data15.py (an AudioCaps clip whose captions match two candidates is dropped).
CHOSEN     : the 14 classes actually used for training/testing (order fixes the class index).
CLAP_ALSO  : extra AudioSet label mids accepted by the CLAP rank check only.
Usage (library, no script): from events_classes import EVENTS, CHOSEN, CLAP_ALSO
"""
# value tuple: (AudioSet-strong label mids for the call, AudioCaps caption regex (lower-cased text),
#               3 training text prompts, 1 held-out "unseen" prompt used for generalisation tests)
EVENTS = {
    "dog_bark": (["/m/05tny_", "/m/07rc7d9", "/m/07r_k2n"], r"\bdogs? (barks?|barking|yip|yap)|\bbarking\b|\bbarks\b",
                 ["a dog barking", "a dog barks several times", "barking of a dog"], "a puppy yapping at the door"),
    "cat_meow": (["/m/07qrkrw"], r"\bmeow|\bcats? (meow|mew|cry|cries)",
                 ["a cat meowing", "a cat meows several times", "the meow of a cat"], "a kitten crying for food"),
    "bird_chirp": (["/m/07pggtn", "/m/020bb7"], r"\bbirds? (chirp|tweet|sing|call|whistl)|\bchirping\b|\btweeting\b",
                   ["birds chirping", "a bird tweeting", "small birds calling"], "sparrows chirping in a garden"),
    "rooster_crow": (["/m/07qn5dc"], r"\brooster|\bcock-?a-?doodle|\bcrows? (loudly|repeatedly)|\bcrowing",
                     ["a rooster crowing", "a rooster crows", "cock-a-doodle-doo of a rooster"], "a cockerel at dawn on a farm"),
    "chicken_cluck": (["/m/07st89h"], r"\bchickens? (cluck|bawk|squawk)|\bclucking|\bclucks\b|\bhens? (cluck|squawk)",
                      ["chickens clucking", "a hen clucking", "hens clucking in a coop"], "poultry pecking and clucking in a yard"),
    "cow_moo": (["/m/07rpkh9"], r"\bmoo|\bcows? (moo|low|bellow)",
                ["a cow mooing", "a cow moos", "cattle mooing"], "a calf calling in a barn"),
    "sheep_bleat": (["/m/07q0h5t"], r"\bbleat|\bsheep (baa|bleat|call)|\bgoats? (bleat|baa|call)|\bbaa",
                    ["a sheep bleating", "a goat bleating", "sheep baaing"], "lambs calling in a field"),
    "pig_oink": (["/t/dd00018"], r"\boink|\bpigs? (oink|grunt|squeal|snort)",
                 ["a pig oinking", "pigs grunting", "a pig squealing"], "hogs snorting in a pen"),
    # (?!bou?r) keeps 'neighbour'/'neighbor' out; whinn(y|ies|ied|ying) covers the verb forms.
    "horse_neigh": (["/m/07q5rw0"], r"\bneigh(?!bou?r)|\bwhinn(y|ies|ied|ying)\b|\bhorses? (neigh|whinn|snort)",
                    ["a horse neighing", "a horse whinnies", "the neigh of a horse"], "a pony calling in a stable"),
    "duck_quack": (["/m/07qdb04"], r"\bquack|\bducks? (quack|call)",
                   ["a duck quacking", "ducks quacking", "the quack of a duck"], "mallards on a pond"),
    "crow_caw": (["/m/07r5c2p"], r"\bcaw|\bcrows? caw|\bravens?\b",
                 ["a crow cawing", "crows caw", "the caw of a crow"], "a raven calling from a tree"),
    "owl_hoot": (["/m/07r_80w"], r"\bowls? (hoot|call)|\bhooting\b|\bhoots\b",
                 ["an owl hooting", "an owl hoots at night", "the hoot of an owl"], "a night bird calling in the woods"),
    "pigeon_coo": (["/m/07r_25d"], r"\bcoo\b|\bcooing|\bcoos\b|\bpigeons? (coo|call)|\bdoves? (coo|call)",
                   ["a pigeon cooing", "doves cooing", "the coo of a pigeon"], "pigeons on a city rooftop"),
    "frog_croak": (["/m/07st88b"], r"\bcroak|\bfrogs? (croak|ribbit|call)|\bribbit",
                   ["a frog croaking", "frogs croak", "the croak of a frog"], "toads calling by a pond at night"),
    "church_bell": (["/m/03w41f"], r"\bchurch bells?|\bbells? (ring|rings|ringing|toll|tolling|chime|chiming)",
                    ["church bells ringing", "the sound of a church bell tolling", "a large bell ringing in a tower"], "bells ringing at a cathedral"),
    "doorbell": (["/m/03wwcy"], r"\bdoorbell|\bdoor bell",
                 ["a doorbell ringing", "someone rings the doorbell", "a doorbell chime"], "a visitor at the front door"),
    "knock": (["/m/07r4wb8"], r"\bknock(s|ing|ed)?( loudly| repeatedly| several times)? (on|at)\b|\bdoor knock|\bknocks? on",
              ["knocking on a door", "someone knocks on wood", "a knock on the door"], "a neighbour tapping at the door"),
    "cough": (["/m/01b_21"], r"\bcough",
              ["a person coughing", "someone coughs several times", "a man coughing"], "a sick child with a cough"),
    "gunshot": (["/m/032s66"], r"\bgunshots?|\bgunfire|\bguns? (fire|fired|shot)|\bshots? (fire|ring)",
                ["gunshots", "a gun firing several shots", "gunfire"], "shots at a shooting range"),
    "turkey_gobble": (["/m/07svc2k"], r"\bgobbl|\bturkeys?\b",
                      ["a turkey gobbling", "turkeys gobble", "the gobble of a turkey"], "a tom turkey on a farm"),
    "goose_honk": (["/m/07qwf61"], r"\bgeese|\bgoose",
                   ["geese honking", "a goose honks", "a flock of geese calling"], "wild geese flying over a lake"),
}
# the 14 classes used in the experiments (events_stats.py reports clip counts for every candidate)
CHOSEN = ["bird_chirp", "dog_bark", "sheep_bleat", "cat_meow", "duck_quack", "pigeon_coo", "pig_oink", "frog_croak",
          "horse_neigh", "rooster_crow", "cow_moo", "church_bell", "gunshot", "cough"]
# extra AudioSet labels accepted by the CLAP check only (CLAP often names the animal rather than its call)
CLAP_ALSO = {"dog_bark": ["/m/0bt9lr"], "cat_meow": ["/m/01yrx"], "bird_chirp": ["/m/015p6"], "rooster_crow": ["/m/09b5t"],
             "chicken_cluck": ["/m/09b5t"], "cow_moo": ["/m/01xq0k1"], "sheep_bleat": ["/m/07bgp", "/m/03fwl"], "pig_oink": ["/m/068zj"],
             "horse_neigh": ["/m/03k3r"], "duck_quack": ["/m/09ddx"], "crow_caw": ["/m/04s8yn"], "owl_hoot": ["/m/09d5_"],
             "pigeon_coo": ["/m/0h0rv"], "frog_croak": ["/m/09ld4"], "church_bell": ["/m/0395lw"], "goose_honk": ["/m/09ddx"],
             "turkey_gobble": ["/m/01rd7k"]}
