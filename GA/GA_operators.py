import random
from dataclasses import replace

#  SELECTION 

def roulette_selection(population, fitness_scores, count):
    if sum(fitness_scores) == 0:
        return random.choices(population, k=count)

    return random.choices( population, weights=fitness_scores, k=count )

def tournament_selection(population, fitness_scores, count):
    selected = []

    for _ in range(count):
        indexes = random.sample( range(len(population)), min(3, len(population)) )

        best_index = max( indexes, key=lambda i: fitness_scores[i] )

        selected.append(population[best_index])

    return selected


def rank_selection(population, fitness_scores, count):
    pairs = list(zip(population, fitness_scores))
    pairs.sort(key=lambda item: item[1])

    sorted_population = [item[0] for item in pairs]
    weights = list(range(1, len(sorted_population) + 1))

    return random.choices( sorted_population, weights=weights, k=count )

#  CROSSOVER 

def one_point_crossover(parent1, parent2):
    if len(parent1) < 2:
        return parent1[:], parent2[:]

    point = random.randint(1, len(parent1) - 1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return child1, child2

def two_point_crossover(parent1, parent2):
    if len(parent1) < 3:
        return one_point_crossover(parent1, parent2)

    point1, point2 = sorted( random.sample(range(1, len(parent1)), 2) )

    child1 = ( parent1[:point1] + parent2[point1:point2] + parent1[point2:] )

    child2 = ( parent2[:point1] + parent1[point1:point2] + parent2[point2:] )

    return child1, child2

def uniform_crossover(parent1, parent2):
    child1 = []
    child2 = []

    for gene1, gene2 in zip(parent1, parent2):
        if random.random() < 0.5:
            child1.append(gene1)
            child2.append(gene2)
        else:
            child1.append(gene2)
            child2.append(gene1)

    return child1, child2

#  MUTATION 
def random_mutation(chromosome, days, timeslots, room_ids, rate, suitable_rooms=None):
    result = chromosome[:]
    for i, gene in enumerate(result):
        if random.random() < rate:
            choice = random.choice(["day", "timeslot", "room_id"])
            if choice == "day":
                result[i] = replace(gene, day=random.choice(days))
            elif choice == "timeslot":
                result[i] = replace(gene, timeslot=random.choice(timeslots))
            else:
                allowed = suitable_rooms.get(gene.course_id, room_ids) if suitable_rooms else room_ids
                result[i] = replace(gene, room_id=random.choice(allowed))
    return result

def room_mutation(chromosome, days, timeslots, room_ids, rate, suitable_rooms=None):
    result = chromosome[:]
    for i, gene in enumerate(result):
        if random.random() < rate:
            allowed = suitable_rooms.get(gene.course_id, room_ids) if suitable_rooms else room_ids
            result[i] = replace(gene, room_id=random.choice(allowed))
    return result

def time_mutation(chromosome, days, timeslots, room_ids, rate):
    result = chromosome[:]

    for i, gene in enumerate(result):
        if random.random() < rate:
            result[i] = replace( gene, day=random.choice(days), timeslot=random.choice(timeslots) )

    return result

def swap_mutation(chromosome, days, timeslots, room_ids, rate):
    result = chromosome[:]

    if len(result) >= 2 and random.random() < rate:
        i, j = random.sample(range(len(result)), 2)

        gene1 = result[i]
        gene2 = result[j]

        result[i] = replace(
            gene1,
            day=gene2.day,
            timeslot=gene2.timeslot,
            room_id=gene2.room_id
        )

        result[j] = replace(
            gene2,
            day=gene1.day,
            timeslot=gene1.timeslot,
            room_id=gene1.room_id
        )

    return result

#  METHODS 

SELECTION_METHODS = {
    "Roulette": roulette_selection,
    "Tournament": tournament_selection,
    "Rank": rank_selection
}

CROSSOVER_METHODS = {
    "One Point": one_point_crossover,
    "Two Point": two_point_crossover,
    "Uniform": uniform_crossover
}

MUTATION_METHODS = {
    "Random": random_mutation,
    "Time Only": time_mutation,
    "Room Only": room_mutation,
    "Swap": swap_mutation
}
