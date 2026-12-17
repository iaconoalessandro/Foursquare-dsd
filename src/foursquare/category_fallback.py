"""Compatibility for labels outside the study catalogue, including raw spellings."""

from pyspark.sql import functions as F


def classify_unlisted(text):
    """Apply the historical rules in priority order to a lower-case label.

    Specific college sports precede the general college rule. The bar suffix
    excludes Juice Bar so the food rule can recognise it. Unmatched labels stay null.
    """
    # Read each pattern as a list of alternatives separated by |. The signs ^ and $
    # mark the start and end of the label. For example, ^road$ matches only Road.
    home = (
        r"^(home \(private\)|residence|residential building.*|housing development|assisted living|hotel|hostel|motel"
        r"|bed & breakfast|resort|boarding house|hotel pool|college residence hall|fraternity house|sorority house)$"
    )
    leisure_moved = (
        r"^(gym.*|pool|yoga studio|martial arts dojo|climbing gym|athletic.*|tennis.*|soccer field"
        r"|basketball court|baseball field|hockey field|volleyball court|skate park|skating rink|track"
        r"|golf course|stables|ski area|ski lodge|surf spot|dance studio|college (gym|rec center|track"
        r"|tennis court|soccer field|football field|basketball court|hockey rink|stadium)"
        r"|church|mosque|temple|synagogue|shrine|spiritual center)$"
    )
    outdoors_moved = r"^(road|pier|rest area|tourist information center|historic site|public art)$"
    transport = (
        r"^(train station|train|subway|light rail|platform|bus station|bus line|airport.*|plane|taxi"
        r"|boat or ferry|ferry|travel lounge|general travel|travel & transport|rental car location"
        r"|bike rental / bike share|moving target|travel agency|parking|gas station / garage)$"
    )
    nightlife = (
        r"((?<!juice )bar|^pub|nightclub|^roof deck|^lounge|beer garden|brewery|speakeasy|strip club"
        r"|other nightlife|nightlife spot|distillery|winery)$"
    )
    college = (
        r"^(college.*|university|general college & university|community college|law school|medical school"
        r"|trade school|student center)$"
    )
    food = (
        r"(restaurant|steakhouse|^diner|gastropub|place$|joint$|^caf[eé\x1a]|coffee shop|tea room|bakery"
        r"|ice cream|dessert|cupcake|food truck|food court|deli / bodega|breakfast spot|noodle house"
        r"|fish & chips|bagel|donut|frozen yogurt|^yogurt|juice bar|^food$|^cafeteria|gaming cafe|internet cafe)"
    )
    leisure = (
        r"(museum|art gallery|movie theater|multiplex|^theater|indie theater|music venue|concert hall"
        r"|rock club|jazz club|opera house|performing arts|comedy club|stadium|hockey arena|cricket ground"
        r"|racetrack|casino|arcade|bowling alley|^zoo|aquarium|theme park|water park|planetarium"
        r"|general entertainment|arts & entertainment|pool hall|^fair$)"
    )
    outdoors = (
        r"^(park|plaza|garden|other great outdoors|river|lake|beach|bridge|scenic lookout|harbor / marina"
        r"|island|mountain|hiking trail|trail|campground|farm|field|sculpture garden|hot spring|vineyard"
        r"|volcanoes|well|lighthouse|castle|cemetery|playground|dog run|neighborhood|city"
        r"|monument / landmark|outdoors & recreation)$"
    )
    work = (
        r"^(office|building|tech startup|coworking space|conference room|meeting room|convention center"
        r"|event space|government building|city hall|capitol building|courthouse|embassy / consulate"
        r"|police station|fire station|post office|library|hospital|medical center|doctor's office"
        r"|dentist's office|emergency room|school|high school|middle school|elementary school|nursery school"
        r"|music school|military base|factory|radio station|non-profit|campaign office|design studio"
        r"|laboratory|animal shelter|recycling facility|funeral home|voting booth|professional & other places"
        r"|auditorium)$"
    )
    shopping = (
        r"(store|shop|mall|market|boutique|drugstore|salon|spa / massage|bank|car dealership|car wash"
        r"|laundry|tattoo|optical|veterinarian|pet service|real estate|financial|credit union"
        r"|photography lab|butcher|newsstand|garden center|hunting supply|storage facility|daycare)"
    )
    rules = [
        ("Home", home),
        ("Leisure", leisure_moved),
        ("Outdoors", outdoors_moved),
        ("Transport", transport),
        ("Nightlife", nightlife),
        ("Work", college),
        ("Food", food),
        ("Leisure", leisure),
        ("Outdoors", outdoors),
        ("Work", work),
        ("Shopping", shopping),
    ]
    first_class, first_pattern = rules[0]
    result = F.when(text.rlike(first_pattern), first_class)
    for name, pattern in rules[1:]:
        result = result.when(text.rlike(pattern), name)
    return result
