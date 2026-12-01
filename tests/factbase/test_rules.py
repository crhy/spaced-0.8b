from factbase.extract import extract_rules
from factbase.schema import Schema

S = Schema()


def triples(text):
    return [(f["entity"].lower(), f["relation"], f["value"].lower())
            for f in extract_rules(text, S) if f["kind"] == "fact"]


def negates(text):
    return [(f["entity"].lower(), f["relation"], f["value"].lower())
            for f in extract_rules(text, S) if f["kind"] == "negate"]


def t_born_in():
    assert triples("Marie Curie was born in Warsaw.") == [
        ("marie curie", "born_in", "warsaw")]
    assert triples("Sofia is from Lisbon.") == [("sofia", "born_in", "lisbon")]
    assert triples("Alan was born in Cambridge in 1912.") == [
        ("alan", "born_in", "cambridge")]


def t_lives_in():
    assert triples("Grace Hopper lives in Brooklyn.") == [
        ("grace hopper", "lives_in", "brooklyn")]
    assert triples("Yuki moved to Kyoto.") == [("yuki", "lives_in", "kyoto")]


def t_capital():
    assert triples("Lima is the capital of Peru.") == [
        ("peru", "capital_of", "lima")]
    assert triples("The capital of Bolivia is Sucre.") == [
        ("bolivia", "capital_of", "sucre")]
    assert triples("The capital city of Ghana is Accra.") == [
        ("ghana", "capital_of", "accra")]


def t_prefers():
    assert triples("Nadia prefers black coffee.") == [
        ("nadia", "prefers", "black coffee")]
    assert triples("rhY's favourite drink is tea.") == [
        ("rhy", "prefers", "tea")]


def t_likes():
    assert triples("Amina likes jazz.") == [("amina", "likes", "jazz")]
    assert triples("Pierre loves cycling.") == [("pierre", "likes", "cycling")]
    assert triples("Rui is into chess.") == [("rui", "likes", "chess")]
    assert triples("Hana is fond of poetry.") == [("hana", "likes", "poetry")]


def t_uses_works_based():
    assert triples("Grace uses COBOL.") == [("grace", "uses", "cobol")]
    assert triples("Omar works at Oslo City Hall.") == [
        ("omar", "works_at", "oslo city hall")]
    assert triples("Acme is headquartered in Malmo.") == [
        ("acme", "based_on", "malmo")]
    assert triples("Toyota is based in Nagoya.") == [
        ("toyota", "based_on", "nagoya")]


def t_nationality():
    assert triples("Katherine holds Canadian nationality.") == [
        ("katherine", "nationality", "canadian")]


def t_negations():
    assert ("tove", "likes", "sushi") in negates("Tove quit sushi.")
    assert ("dana", "lives_in", "oslo") in negates(
        "Dana no longer lives in Oslo.")
    assert ("manon", "born_in", "ghent") in negates("Manon is not from Ghent.")
    assert ("nina", "likes", "jazz") in negates("Nina does not like jazz.")


def t_no_pronoun_entities():
    assert triples("It is not obvious.") == []
    assert triples("There was a party.") == []


def t_one_reading_per_sentence():
    got = extract_rules("Dana no longer lives in Oslo.", S)
    kinds = {(x["kind"], x["relation"], x["value"].lower()) for x in got}
    assert ("negate", "lives_in", "oslo") in kinds
    assert ("fact", "lives_in", "oslo") not in kinds
