"""The price of finitely many switches: predicted loss, density of the switches, placement rule, test problems."""
from .law import Density, best_number, beta, law, price_law
from .place import equal_mass_start, placement_rule
from .refine import descend, multistart, newton
